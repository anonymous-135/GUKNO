from flax import nnx
import optax
import chex
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec


DATA_AXIS = "data"


class SampleWeightedAverage(nnx.metrics.Average):
    """Average batch-reduced metrics using the number of samples per batch."""

    def update(self, sample_count=None, **kwargs) -> None:
        if self.argname not in kwargs:
            raise TypeError(f"Expected keyword argument '{self.argname}'")
        values = jnp.asarray(kwargs[self.argname])
        if sample_count is None:
            sample_count = values.size
        sample_count = jnp.asarray(sample_count, dtype=self.count.dtype)
        self.total[...] += values.mean() * sample_count
        self.count[...] += sample_count


def validate_loss_setup(loss_fn, *, weights=None, ema_model=None):
    """Validate invariant loss inputs once, before compiling train/eval steps."""
    if getattr(loss_fn, "requires_weights", False):
        if weights is None:
            raise ValueError("This loss function requires explicit weights.")
        required_weight_names = getattr(
            loss_fn,
            "required_weight_names",
            None,
        )
        if required_weight_names is not None:
            received_weight_names = set(weights)
            expected_weight_names = set(required_weight_names)
            if received_weight_names != expected_weight_names:
                missing = sorted(expected_weight_names - received_weight_names)
                unexpected = sorted(received_weight_names - expected_weight_names)
                raise ValueError(
                    "Loss weights do not match this loss interface. "
                    f"Missing: {missing}; unexpected: {unexpected}."
                )
    if getattr(loss_fn, "requires_ema_model", False) and ema_model is None:
        raise ValueError("This loss function requires an EMA model.")


def _mean_over_devices(tree):
    """Average floating leaves over the data axis; other leaves are kept."""
    return jax.tree.map(
        lambda x: jax.lax.pmean(x, DATA_AXIS)
        if jnp.issubdtype(jnp.result_type(x), jnp.inexact)
        else x,
        tree,
    )


def data_parallel_value_and_grad(loss_fn, mesh, model, batch, **loss_kwargs):
    """``nnx.value_and_grad(loss_fn, has_aux=True)`` with the batch split over ``mesh``.

    Every device evaluates the loss and its gradient on its part of the batch
    (``shard_map``; plain sharding annotations make XLA gather the batch and
    repeat the whole computation on every device). The loss, the auxiliary
    metrics and the gradients are then averaged over the devices, which equals
    the full-batch value for losses that are means over equal-sized parts.
    Modules among the keyword arguments (an EMA model, RNG streams) are passed
    replicated, together with the model so that shared variables stay shared,
    and their updated state (RNG counters) is written back.
    """
    graph_names = tuple(k for k, v in loss_kwargs.items() if nnx.graph.is_graph_node(v))
    array_kwargs = {
        k: v for k, v in loss_kwargs.items()
        if k not in graph_names and not isinstance(v, (bool, int, float, str, type(None)))
    }
    static_kwargs = {
        k: v for k, v in loss_kwargs.items()
        if k not in graph_names and k not in array_kwargs
    }
    graphdef, state = nnx.split((model, tuple(loss_kwargs[k] for k in graph_names)))

    def local(state, batch, array_kwargs):
        local_model, objects = nnx.merge(graphdef, state)
        kwargs = {**static_kwargs, **array_kwargs, **dict(zip(graph_names, objects))}
        (loss, aux), grads = nnx.value_and_grad(loss_fn, has_aux=True)(
            local_model, batch, **kwargs
        )
        loss, aux, grads = _mean_over_devices((loss, aux, grads))
        _, new_state = nnx.split((local_model, objects))
        return (loss, aux), grads, new_state

    replicated, by_batch = PartitionSpec(), PartitionSpec(DATA_AXIS)
    (loss, aux), grads, new_state = jax.shard_map(
        local,
        mesh=mesh,
        in_specs=(replicated, by_batch, replicated),
        out_specs=replicated,
        check_vma=False,
    )(state, batch, array_kwargs)
    nnx.update((model, tuple(loss_kwargs[k] for k in graph_names)), new_state)
    return (loss, aux), grads


def get_train_eval(
    loss_fn,
    use_ema_encoder=False,
    update_ema_every_step=True,
    mesh=None,
):
    # EMA model views can share non-parameter buffers with the online graph.
    # Donating that graph would present the same buffer as both donated and
    # non-donated in one executable. The optimizer state remains unaliased and
    # safe to donate in either mode.
    donated_arguments = (
        ("optimizer",)
        if use_ema_encoder
        else ("model", "optimizer")
    )

    @nnx.jit(donate_argnames=donated_arguments)
    @chex.assert_max_traces(1)
    def train_step(
        model : nnx.Module,
        optimizer: nnx.Optimizer,
        metrics: nnx.Metric,
        grad_norm: nnx.Metric,
        rng,
        ema: nnx.EMA | None = None,
        ema_model: nnx.Module | None = None,
        batch=None,
        weights=None,
        update_step=None,
        ):
        loss_kwargs = (
            {"ema_model": ema_model}
            if use_ema_encoder
            else {}
        )
        if getattr(loss_fn, "supports_diagnostic_control", False):
            loss_kwargs["compute_diagnostics"] = getattr(
                loss_fn,
                "training_compute_diagnostics",
                True,
            )
        if getattr(loss_fn, "supports_update_step", False):
            loss_kwargs["update_step"] = update_step
        if getattr(loss_fn, "requires_weights", False):
            loss_kwargs["weights"] = weights
        if getattr(loss_fn, "requires_rng", True):
            loss_kwargs["rng"] = rng
        if mesh is None:
            (total_loss, (loss_terms, logged_metrics)), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model, batch, **loss_kwargs)
        else:
            (total_loss, (loss_terms, logged_metrics)), grads = data_parallel_value_and_grad(
                loss_fn, mesh, model, batch, **loss_kwargs
            )
        metrics.update(**logged_metrics)
        grad_norm.update(grad_norm=optax.global_norm(grads))
        optimizer.update(model, grads)
        if use_ema_encoder and update_ema_every_step:
            ema.update(model)

    @nnx.jit
    def eval_step(
        model: nnx.Module,
        metrics: nnx.Metric,
        rng,
        ema_model: nnx.Module | None = None,
        batch=None,
        weights=None,
        update_step=None,
        ):
        loss_kwargs = (
            {"ema_model": ema_model}
            if use_ema_encoder
            else {}
        )
        if getattr(loss_fn, "supports_update_step", False):
            loss_kwargs["update_step"] = update_step
        if getattr(loss_fn, "requires_weights", False):
            loss_kwargs["weights"] = weights
        if getattr(loss_fn, "requires_rng", True):
            loss_kwargs["rng"] = rng
        total_loss, (loss_terms, logged_metrics) = loss_fn(model, batch, **loss_kwargs)
        first_leaf = jax.tree.leaves(batch)[0]
        sample_count = first_leaf.shape[0] if first_leaf.ndim else 1
        metrics.update(sample_count=sample_count, **logged_metrics)

    return train_step, eval_step
