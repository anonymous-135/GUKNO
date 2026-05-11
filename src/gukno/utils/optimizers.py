import jax
from flax import nnx
import optax
from optax import schedules
from gukno.utils.stiefel_optimizer import stiefel_vectoradam, stiefel_muon_admm

def get_lr_schedule(name="cosine", warmup_steps=0,**kwargs):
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

        def get_keys(path):
            return [e.key for e in path if isinstance(e, jax.tree_util.DictKey)]

        return optax.contrib.muon(
            lr_schedule,
            ns_coeffs=ns_coeffs,
            ns_steps=6,
            muon_weight_dimension_numbers=jax.tree.map_with_path(
                lambda path, param: optax.contrib.MuonDimensionNumbers()
                if param.ndim > 1 and not set(["hidden_layers"]).isdisjoint(get_keys(path))
                else None,
                nnx.pure(nnx.state(model, nnx.Param)),
            ),
            weight_decay=0.0001,
            adam_weight_decay=0.0001,
        )

    return get_optimizer(name)(lr_schedule)

def _has_stiefel_params(model):
    """Check if the model has any parameters with 'stiefel' in their path."""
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
        )
        energy_lr_schedule = get_lr_schedule(
            optim_config.lr_schedule,
            learning_rate=optim_config.energy_learning_rate,
            warmup_steps=optim_config.warmup_steps,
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
        lr_schedule = get_lr_schedule(
            optim_config.lr_schedule,
            learning_rate = optim_config.learning_rate,
            warmup_steps = optim_config.warmup_steps,
        )

        if optim_config.optimizer == "muon":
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

            def get_keys(path):
                return [e.key for e in path if isinstance(e, jax.tree_util.DictKey)]

            tx = optax.contrib.muon(lr_schedule,
                    ns_coeffs=ns_coeffs,
                    ns_steps=6,
                    muon_weight_dimension_numbers=jax.tree.map_with_path(
                        lambda path, param: optax.contrib.MuonDimensionNumbers(-2, -1) if param.ndim > 1 and not set(["hidden_layers"]).isdisjoint(get_keys(path)) else None,
                        nnx.pure(nnx.state(model, nnx.Param))
                        ),
                    weight_decay=0.0001,
                    adam_weight_decay = 0.0001,
                )
        else:
            tx = get_optimizer(optim_config.optimizer)(lr_schedule)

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

        stiefel_lr_schedule = get_lr_schedule(
            optim_config.lr_schedule,
            learning_rate=stiefel_lr,
            warmup_steps=optim_config.warmup_steps)

        if stiefel_optim == 'pogo':
            tx_stiefel = stiefel_vectoradam(
                learning_rate=stiefel_lr_schedule,
                lam=stiefel_lam,
                find_root=stiefel_find_root,
            )
        elif stiefel_optim == "muon":
            tx_stiefel = stiefel_muon_admm(
                learning_rate=stiefel_lr_schedule,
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
