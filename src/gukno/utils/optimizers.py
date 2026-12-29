from collections.abc import Mapping
import contextlib
import itertools

import jax
import jax.numpy as jnp
from flax import nnx
import optax
from optax import schedules
from gukno.utils.stiefel_optimizer import stiefel_vectoradam, stiefel_muon_admm


def _path_dict_keys(path):
    return [entry.key for entry in path if isinstance(entry, jax.tree_util.DictKey)]


def _muon_weight_dimension_numbers(path, param):
    """Select hidden-layer matrix weights, excluding vmapped vectors.

    NNX ``vmap`` prepends a layer axis to every parameter.  A hidden-layer
    bias therefore has shape ``(num_layers, channels)`` and passes a naive
    ``ndim > 1`` check, even though it is still a batch of vectors rather than
    a matrix weight.  Muon is intended for the kernels themselves; biases,
    normalization scales, and other vectors use its Adam fallback.
    """
    keys = _path_dict_keys(path)
    if (
        param.ndim > 1
        and "hidden_layers" in keys
        and "kernel" in keys
    ):
        return optax.contrib.MuonDimensionNumbers(-2, -1)
    # U-Net stepper (baselines/unet_stepper.py): hidden convolution kernels
    # (taps..., in, out) are orthogonalized as (taps x in, out) matrices, the
    # usual Muon treatment of convolutions. The input lift and output
    # projection stay on the Adam fallback, as first and last layers do.
    if (
        param.ndim >= 3
        and "unet" in keys
        and "kernel" in keys
        and "lift" not in keys
        and "project" not in keys
    ):
        return optax.contrib.MuonDimensionNumbers(tuple(range(param.ndim - 1)), param.ndim - 1)
    return None


# --------------------------------------------------------------------------- #
#  Muon with Newton-Schulz batched across same-shaped weights
# --------------------------------------------------------------------------- #
# Optax orthogonalizes every Muon leaf separately. GUKNO has six Glow blocks
# with identical coupling networks, so its 30 hidden-layer kernels come in five
# shapes. Stacking same-shaped (reshaped) leaves and orthogonalizing each stack
# in one vmapped call gives the same per-matrix result (the Frobenius
# preconditioning stays per matrix) with ~6x fewer small kernels. Measured on
# the RTX 5090 (final recipe, NLS): 29.2 -> 25.6 ms per update at horizon 8,
# 126.0 -> 122.5 ms at horizon 64. The optimizer state is unchanged.
#
# This relies on two private optax names (``_muon.jax`` inside
# ``scale_by_muon``'s update and ``_compute_muon_reshape``); if they are
# missing, the stock per-leaf orthogonalization is used.
# tests/test_grouped_muon.py checks the result against stock Muon.

def _grouped_orthogonalize_map(muon_module, original_jax):
    is_dim_nums = muon_module._is_weight_dim_nums

    def grouped_map(orthogonalize, updates, dim_nums):
        leaves, treedef = original_jax.tree.flatten(updates)
        dims = original_jax.tree.flatten(dim_nums, is_leaf=is_dim_nums)[0]
        if len(dims) != len(leaves) or not all(is_dim_nums(d) for d in dims):
            return None
        stacked, inverses = [], []
        for leaf, dim in zip(leaves, dims):
            reshape, inverse = muon_module._compute_muon_reshape(leaf, dim)
            stacked.append(reshape(leaf))
            inverses.append(inverse)
        groups = {}
        for index, matrices in enumerate(stacked):
            groups.setdefault((matrices.shape[1:], matrices.dtype), []).append(index)
        batched = muon_module.MuonDimensionNumbers(reduction_axis=1, output_axis=2)
        results = [None] * len(leaves)
        for indices in groups.values():
            sizes = [stacked[i].shape[0] for i in indices]
            out = orthogonalize(jnp.concatenate([stacked[i] for i in indices]), batched)
            parts = jnp.split(out, list(itertools.accumulate(sizes))[:-1])
            for i, part in zip(indices, parts, strict=True):
                results[i] = inverses[i](part)
        return original_jax.tree.unflatten(treedef, results)

    class _Tree:
        def __getattr__(self, name):
            return getattr(original_jax.tree, name)

        def map(self, f, *trees, is_leaf=None, **kwargs):
            if is_leaf is is_dim_nums and len(trees) == 2 and not kwargs:
                result = grouped_map(f, *trees)
                if result is not None:
                    return result
            return original_jax.tree.map(f, *trees, is_leaf=is_leaf, **kwargs)

    class _Jax:
        tree = _Tree()

        def __getattr__(self, name):
            return getattr(original_jax, name)

    return _Jax()


def _grouped_scale_by_muon(muon_module, original_scale_by_muon):
    def scale_by_muon(*args, **kwargs):
        inner = original_scale_by_muon(*args, **kwargs)

        def update_fn(updates, state, params=None):
            # Trace-time swap, scoped to the orthogonalizing transform only.
            original_jax = muon_module.jax
            muon_module.jax = _grouped_orthogonalize_map(muon_module, original_jax)
            try:
                return inner.update(updates, state, params)
            finally:
                muon_module.jax = original_jax

        return optax.GradientTransformation(inner.init, update_fn)

    return scale_by_muon


@contextlib.contextmanager
def _muon_with_grouped_newton_schulz():
    """While constructing ``optax.contrib.muon``, batch its orthogonalization."""
    try:
        from optax.contrib import _muon
        _muon.jax, _muon._compute_muon_reshape, _muon._is_weight_dim_nums
        original = _muon.scale_by_muon
    except (ImportError, AttributeError):
        yield
        return
    _muon.scale_by_muon = _grouped_scale_by_muon(_muon, original)
    try:
        yield
    finally:
        _muon.scale_by_muon = original


def _conjugate_gradient_transform():
    """Turn JAX complex derivatives into Euclidean descent directions."""
    return optax.stateless(
        lambda updates, params: optax.tree_utils.tree_conj(updates)
    )


def _find_schedule_free_states(value):
    """Find Schedule-Free states inside chained/partitioned optimizer state."""
    if isinstance(value, optax.contrib.ScheduleFreeState):
        return [value]
    if isinstance(value, Mapping):
        return [
            state
            for child in value.values()
            for state in _find_schedule_free_states(child)
        ]
    if isinstance(value, (tuple, list)):
        return [
            state
            for child in value
            for state in _find_schedule_free_states(child)
        ]
    return []


def get_optimizer_eval_params(
    optimizer: nnx.Optimizer,
    model: nnx.Module,
):
    """Return pure parameters appropriate for evaluation.

    Schedule-Free trains at its primary ``y`` iterate but evaluates the
    averaged ``x`` iterate reconstructed from optimizer state.  In guKNO the
    Schedule-Free transformation is deliberately restricted to ordinary
    parameters: direct Stiefel parameters use a separate manifold optimizer.
    Optax therefore stores a masked ``z`` tree inside a nested partition state.
    Filling those masked leaves with their live values makes Optax's official
    evaluation helper leave the manifold branch unchanged.

    For conventional optimizers this simply returns the online parameters.
    """
    params = nnx.to_pure_dict(nnx.state(model, nnx.Param))
    schedule_free_states = _find_schedule_free_states(optimizer.opt_state)
    if not schedule_free_states:
        return params
    if len(schedule_free_states) != 1:
        raise ValueError(
            "Expected exactly one Schedule-Free optimizer branch, found "
            f"{len(schedule_free_states)}."
        )
    def is_masked_node(value):
        return isinstance(value, optax.MaskedNode)

    # The Schedule-Free branch is masked by the outer Stiefel partition. Fill
    # those masked leaves with their live values before reconstructing x.
    for schedule_free_state in schedule_free_states:
        z = schedule_free_state.z
        if isinstance(z, nnx.State):
            z = nnx.to_pure_dict(z)
        z = jax.tree.map(
            lambda z_value, param: (
                param if is_masked_node(z_value) else z_value
            ),
            z,
            params,
            is_leaf=is_masked_node,
        )
        b1 = schedule_free_state.b1
        if isinstance(b1, nnx.Variable):
            b1 = b1.get_value()
        pure_schedule_free_state = schedule_free_state._replace(b1=b1, z=z)
        params = optax.contrib.schedule_free_eval_params(
            pure_schedule_free_state,
            params,
        )
    return params


def _parse_cosine_restart_steps(value) -> tuple[int, ...]:
    if isinstance(value, str):
        items = tuple(item.strip() for item in value.split(",") if item.strip())
    else:
        items = tuple(value or ())
    try:
        steps = tuple(int(item) for item in items)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "cosine restart steps must be comma-separated integers"
        ) from exc
    if not steps or any(step <= 0 for step in steps):
        raise ValueError("cosine restart steps must be positive and nonempty")
    if any(right <= left for left, right in zip(steps, steps[1:])):
        raise ValueError("cosine restart steps must be strictly increasing")
    return steps


def _cosine_warm_restart_schedule(
    *,
    learning_rate: float,
    warmup_steps: int,
    restart_steps,
    alpha: float,
    exponent: float,
    restart_warmup_steps: int = 0,
    cycle_decay: float = 1.0,
    continuous: bool = False,
):
    """Warm up once, then restart cosine decay at fixed global updates.

    ``restart_steps`` contains the end update of every cosine cycle, including
    the final training update. For example, with a 1,000-update warmup and
    endpoints ``10_000,20_000,100_000``, the cosine cycles span updates
    1,000--10,000, 10,000--20,000, and 20,000--100,000. By default the
    schedule jumps directly back to ``learning_rate`` at each internal
    endpoint.

    ``cycle_decay`` scales the peak of cycle ``i`` (counted from 0) by
    ``cycle_decay**i``. With ``restart_warmup_steps > 0`` every later cycle
    ramps linearly from the previous cycle's final value to its own peak over
    that many updates instead of jumping, then decays over the rest of the
    cycle. Each cycle decays to ``alpha`` times its own peak, or with
    ``continuous`` to the next cycle's peak (the last one to ``alpha`` times
    its own): a smooth, monotone staircase with no restart.
    """
    warmup_steps = int(warmup_steps)
    restart_warmup_steps = int(restart_warmup_steps)
    cycle_decay = float(cycle_decay)
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be non-negative")
    if restart_warmup_steps < 0:
        raise ValueError("restart_warmup_steps must be non-negative")
    if not 0.0 < cycle_decay <= 1.0:
        raise ValueError("cycle_decay must lie in (0, 1]")
    if continuous and restart_warmup_steps:
        raise ValueError("continuous cycles have no restart to warm up")
    endpoints = _parse_cosine_restart_steps(restart_steps)
    if endpoints[0] <= warmup_steps:
        raise ValueError(
            "the first cosine restart step must be after the warmup"
        )

    cycle_starts = (warmup_steps, *endpoints[:-1])
    pieces, boundaries = [], []
    if warmup_steps > 0:
        pieces.append(schedules.linear_schedule(0.0, learning_rate, warmup_steps))
        boundaries.append(warmup_steps)
    previous_end = None
    for index, (start_step, end_step) in enumerate(
        zip(cycle_starts, endpoints, strict=True)
    ):
        peak = learning_rate * cycle_decay**index
        last = index == len(endpoints) - 1
        end_factor = cycle_decay if continuous and not last else alpha
        ramp = restart_warmup_steps if index > 0 else 0
        if ramp >= end_step - start_step:
            raise ValueError(
                "restart_warmup_steps must be shorter than every cosine cycle"
            )
        if ramp:
            pieces.append(schedules.linear_schedule(previous_end, peak, ramp))
            boundaries.append(start_step + ramp)
        pieces.append(
            schedules.cosine_decay_schedule(
                peak, end_step - start_step - ramp, alpha=end_factor, exponent=exponent
            )
        )
        boundaries.append(end_step)
        previous_end = end_factor * peak
    return schedules.join_schedules(pieces, boundaries[:-1])


def get_lr_schedule(name="cosine", warmup_steps=0,**kwargs):
    # Schedule-Free replaces decay with a constant peak learning rate while
    # retaining the same linear warmup used by the existing optimizers.
    if name == "schedule_free":
        name = "constant"

    if name == "cosine_warm_restarts":
        return _cosine_warm_restart_schedule(
            learning_rate=kwargs.get("learning_rate", 1e-3),
            warmup_steps=warmup_steps,
            restart_steps=kwargs.get("restart_steps", ""),
            alpha=kwargs.get("alpha", 1e-3),
            exponent=kwargs.get("exponent", 1.0),
            restart_warmup_steps=kwargs.get("restart_warmup_steps", 0),
            cycle_decay=kwargs.get("cycle_decay", 1.0),
            continuous=kwargs.get("continuous", False),
        )

    decay_schedules = {
        "exponential": schedules.exponential_decay(
            kwargs.get("learning_rate", 1e-3),
            kwargs.get("transition_steps", 2000),
            kwargs.get("decay_rate", 0.9),
            end_value = kwargs.get("end_value", 1e-3),
        ),

        "cosine" : schedules.cosine_decay_schedule(
            kwargs.get("learning_rate", 1e-3),
            kwargs.get("decay_steps", 50000),
            alpha = kwargs.get("alpha", 1e-3),
            exponent = kwargs.get("exponent", 1.0)
        ),

        "linear" : schedules.linear_schedule(
            kwargs.get("learning_rate", 1e-3),
            kwargs.get("end_value", 1e-6),
            kwargs.get("transition_steps", 20000),
        ),

        "constant" : schedules.constant_schedule(
            kwargs.get("learning_rate", 1e-3),
        ),
    }

    decay = decay_schedules[name]

    if warmup_steps > 0:
        warmup = schedules.linear_schedule(
            kwargs.get("init_learning_rate", 0.),
            kwargs.get("learning_rate", 1e-3),
            warmup_steps,
        )
        return schedules.join_schedules([warmup, decay], [warmup_steps])
    else:
        return decay

def get_optimizer(name):
    optimizer = {
        "adam": optax.adam,
        "adamw": optax.adamw,
        "radam": optax.radam,
        "sgd": optax.sgd,
        "nadam": optax.nadam,
        "nadamw" : optax.nadamw,
        "adabelief" : optax.adabelief,
        "lion": optax.lion,
    }
    return optimizer[name]


def _create_eno_optimizer(name, lr_schedule, model):
    if name == "muon":
        ns_coeffs = (
                (3955/1024, -8306/1024, 5008/1024),
                (3735/1024, -6681/1024, 3463/1024),
                (3799/1024, -6499/1024, 3211/1024),
                (4019/1024, -6385/1024, 2906/1024),
                (2677/1024, -3029/1024, 1162/1024),
                (2172/1024, -1833/1024,  682/1024),
            ) # Jiacheng’s six-step coefficients: https://leloykun.github.io/ponder/muon-opt-coeffs/

        return optax.contrib.muon(
            lr_schedule,
            ns_coeffs=ns_coeffs,
            ns_steps=6,
            muon_weight_dimension_numbers=jax.tree.map_with_path(
                _muon_weight_dimension_numbers,
                nnx.pure(nnx.state(model, nnx.Param)),
            ),
            weight_decay=0.0001,
            adam_weight_decay=0.0001,
        )

    return get_optimizer(name)(lr_schedule)

def _has_stiefel_params(model):
    """Check if the model has direct Stiefel parameters."""
    param_state = nnx.pure(nnx.state(model, nnx.Param))
    has_stiefel = [False]
    def check(path, _):
        keys = [e.key for e in path if isinstance(e, jax.tree_util.DictKey)]
        if "stiefel" in keys:
            has_stiefel[0] = True
    jax.tree.map_with_path(check, param_state)
    return has_stiefel[0]


def create_optimizer(optim_config, model, arch_config=None):
    if optim_config.optimizer == "eno":
        eno_optimizer = getattr(optim_config, "eno_optimizer", "adam")
        operator_lr_schedule = get_lr_schedule(
            optim_config.lr_schedule,
            learning_rate=optim_config.operator_learning_rate,
            warmup_steps=optim_config.warmup_steps,
            decay_steps=getattr(optim_config, "cosine_decay_steps", 50_000),
            alpha=getattr(optim_config, "cosine_alpha", 1e-3),
            restart_steps=getattr(optim_config, "cosine_restart_steps", ""),
            restart_warmup_steps=getattr(optim_config, "cosine_restart_warmup_steps", 0),
            cycle_decay=getattr(optim_config, "cosine_cycle_decay", 1.0),
            continuous=getattr(optim_config, "cosine_continuous", False),
        )
        energy_lr_schedule = get_lr_schedule(
            optim_config.lr_schedule,
            learning_rate=optim_config.energy_learning_rate,
            warmup_steps=optim_config.warmup_steps,
            decay_steps=getattr(optim_config, "cosine_decay_steps", 50_000),
            alpha=getattr(optim_config, "cosine_alpha", 1e-3),
            restart_steps=getattr(optim_config, "cosine_restart_steps", ""),
            restart_warmup_steps=getattr(optim_config, "cosine_restart_warmup_steps", 0),
            cycle_decay=getattr(optim_config, "cosine_cycle_decay", 1.0),
            continuous=getattr(optim_config, "cosine_continuous", False),
        )
        label_fn = jax.tree.map_with_path(
            lambda path, _: "operator_net" if "operator_net" in [
                e.key for e in path if isinstance(e, jax.tree_util.DictKey)
            ] else "energy_net",
            nnx.pure(nnx.state(model, nnx.Param)),
        )
        tx = optax.partition(
            {
                'operator_net': _create_eno_optimizer(eno_optimizer, operator_lr_schedule, model),
                'energy_net': _create_eno_optimizer(eno_optimizer, energy_lr_schedule, model),
            },
            label_fn,
        )
    else:
        use_schedule_free = optim_config.optimizer == "schedule_free_adamw"
        if optim_config.lr_schedule == "schedule_free" and not use_schedule_free:
            raise ValueError(
                "optim.lr_schedule='schedule_free' requires "
                "optim.optimizer='schedule_free_adamw'."
            )
        if use_schedule_free and optim_config.lr_schedule != "schedule_free":
            raise ValueError(
                "optim.optimizer='schedule_free_adamw' requires "
                "optim.lr_schedule='schedule_free'."
            )
        lr_schedule = get_lr_schedule(
            optim_config.lr_schedule,
            learning_rate = optim_config.learning_rate,
            warmup_steps = optim_config.warmup_steps,
            decay_steps=getattr(optim_config, "cosine_decay_steps", 50_000),
            alpha=getattr(optim_config, "cosine_alpha", 1e-3),
            restart_steps=getattr(optim_config, "cosine_restart_steps", ""),
            restart_warmup_steps=getattr(optim_config, "cosine_restart_warmup_steps", 0),
            cycle_decay=getattr(optim_config, "cosine_cycle_decay", 1.0),
            continuous=getattr(optim_config, "cosine_continuous", False),
        )

        autoencoder_learning_rate = float(
            getattr(optim_config, "autoencoder_learning_rate", 0.0)
        )
        if autoencoder_learning_rate < 0.0:
            raise ValueError(
                "optim.autoencoder_learning_rate must be non-negative."
            )
        autoencoder_lr_transform = None
        if autoencoder_learning_rate > 0.0 and not use_schedule_free:
            base_learning_rate = float(optim_config.learning_rate)
            if base_learning_rate <= 0.0:
                raise ValueError(
                    "optim.learning_rate must be positive when an "
                    "autoencoder-specific learning rate is used."
                )
            autoencoder_mask = jax.tree.map_with_path(
                lambda path, _: "autoencoder" in _path_dict_keys(path),
                nnx.pure(nnx.state(model, nnx.Param)),
            )
            autoencoder_lr_transform = optax.masked(
                optax.scale(
                    autoencoder_learning_rate / base_learning_rate
                ),
                autoencoder_mask,
            )

        if use_schedule_free:
            schedule_free_b1 = float(
                getattr(optim_config, "schedule_free_b1", 0.9)
            )
            if not 0.0 < schedule_free_b1 < 1.0:
                raise ValueError(
                    "optim.schedule_free_b1 must satisfy 0 < b1 < 1."
                )

            def schedule_free_adamw(learning_rate):
                return optax.contrib.schedule_free_adamw(
                    learning_rate=learning_rate,
                    warmup_steps=int(optim_config.warmup_steps),
                    b1=schedule_free_b1,
                    b2=float(
                        getattr(optim_config, "schedule_free_b2", 0.999)
                    ),
                    eps=float(
                        getattr(optim_config, "schedule_free_eps", 1e-8)
                    ),
                    weight_decay=float(
                        getattr(
                            optim_config,
                            "schedule_free_weight_decay",
                            1e-4,
                        )
                    ),
                    weight_lr_power=float(
                        getattr(
                            optim_config,
                            "schedule_free_weight_lr_power",
                            2.0,
                        )
                    ),
                )

            if autoencoder_learning_rate not in {
                0.0,
                float(optim_config.learning_rate),
            }:
                raise ValueError(
                    "Schedule-Free AdamW requires a single learning rate for "
                    "all ordinary parameters; set "
                    "optim.autoencoder_learning_rate equal to "
                    "optim.learning_rate."
                )
            tx = schedule_free_adamw(float(optim_config.learning_rate))
        elif optim_config.optimizer == "muon":
            #raise NotImplementedError("Muon optimizer currently does not support complex parameters.")

            # Code for Muon optimizer (commented out due to lack of complex parameter support)
            ns_coeffs = (
                (3955/1024, -8306/1024, 5008/1024),
                (3735/1024, -6681/1024, 3463/1024),
                (3799/1024, -6499/1024, 3211/1024),
                (4019/1024, -6385/1024, 2906/1024),
                (2677/1024, -3029/1024, 1162/1024),
                (2172/1024, -1833/1024,  682/1024),
            ) # Jiacheng’s six-step coefficients: https://leloykun.github.io/ponder/muon-opt-coeffs/

            with _muon_with_grouped_newton_schulz():
                tx = optax.contrib.muon(lr_schedule,
                        ns_coeffs=ns_coeffs,
                        ns_steps=6,
                        muon_weight_dimension_numbers=jax.tree.map_with_path(
                            _muon_weight_dimension_numbers,
                            nnx.pure(nnx.state(model, nnx.Param))
                            ),
                        weight_decay=0.0001,
                        adam_weight_decay = 0.0001,
                    )
            if autoencoder_lr_transform is not None:
                tx = optax.chain(tx, autoencoder_lr_transform)
        else:
            tx = get_optimizer(optim_config.optimizer)(lr_schedule)
            if autoencoder_lr_transform is not None:
                tx = optax.chain(tx, autoencoder_lr_transform)

    conjugate_gradients = bool(
        getattr(optim_config, "conjugate_gradients", True)
    )
    if conjugate_gradients:
        # For a real-valued objective, JAX returns the conjugate of the complex
        # Euclidean gradient. Standard Optax transformations expect the descent
        # direction, so conjugate updates before applying the default optimizer.
        # Real-valued leaves are unchanged.
        tx = optax.chain(_conjugate_gradient_transform(), tx)

    # If the model has Stiefel parameters, partition the optimizer so that
    # Stiefel params use a manifold-constrained optimizer while the rest
    # use the standard optimizer.
    if _has_stiefel_params(model):
        stiefel_lr = getattr(optim_config, 'stiefel_learning_rate', None)
        if isinstance(stiefel_lr, str):
            if stiefel_lr.lower() in {"", "none", "null"}:
                stiefel_lr = None
            else:
                stiefel_lr = float(stiefel_lr)
        if stiefel_lr is None:
            stiefel_lr = optim_config.learning_rate
        stiefel_optim = getattr(arch_config, 'stiefel_method', None)
        if stiefel_optim not in {'muon', 'pogo'}:
            raise ValueError(
                "Direct Stiefel parameters require arch.stiefel_method to be "
                f"'muon' or 'pogo', got {stiefel_optim!r}."
            )
        stiefel_lam = getattr(optim_config, 'stiefel_lam', 0.5)
        stiefel_find_root = getattr(optim_config, 'stiefel_find_root', False)
        stiefel_conjugate_gradients = bool(
            getattr(optim_config, "stiefel_conjugate_gradients", True)
        )

        stiefel_lr_schedule = get_lr_schedule(
            getattr(
                optim_config,
                "stiefel_lr_schedule",
                optim_config.lr_schedule,
            ),
            learning_rate=stiefel_lr,
            warmup_steps=optim_config.warmup_steps,
            decay_steps=getattr(optim_config, "cosine_decay_steps", 50_000),
            alpha=getattr(optim_config, "cosine_alpha", 1e-3),
            restart_steps=getattr(optim_config, "cosine_restart_steps", ""),
            restart_warmup_steps=getattr(optim_config, "cosine_restart_warmup_steps", 0),
            cycle_decay=getattr(optim_config, "cosine_cycle_decay", 1.0),
            continuous=getattr(optim_config, "cosine_continuous", False),
        )

        if stiefel_optim == 'pogo':
            tx_stiefel = stiefel_vectoradam(
                learning_rate=stiefel_lr_schedule,
                lam=stiefel_lam,
                find_root=stiefel_find_root,
                conjugate_gradient=stiefel_conjugate_gradients,
            )
        elif stiefel_optim == "muon":
            tx_stiefel = stiefel_muon_admm(
                learning_rate=stiefel_lr_schedule,
                conjugate_gradient=stiefel_conjugate_gradients,
            )
        else:
            raise ValueError(f"Unsupported Stiefel optimizer: {stiefel_optim}")

        # Use optax.partition to apply tx_stiefel to Stiefel params, tx to the rest
        label_fn = jax.tree.map_with_path(
            lambda path, _: "stiefel" if "stiefel" in [
                e.key for e in path if isinstance(e, jax.tree_util.DictKey)
            ] else "default",
            nnx.pure(nnx.state(model, nnx.Param)),
        )
        tx = optax.partition(
            {'default': tx, 'stiefel': tx_stiefel},
            label_fn,
        )

    grad_accum_steps = getattr(optim_config, 'grad_accum_steps', 1)
    if grad_accum_steps > 1:
        tx = optax.MultiSteps(tx, every_k_schedule=grad_accum_steps)

    max_norm = getattr(optim_config, 'max_norm', None)
    if max_norm:
        tx = optax.chain(optax.clip_by_global_norm(max_norm), tx)

    return nnx.Optimizer(model, tx, wrt=nnx.Param)  # ty:ignore[invalid-argument-type]
