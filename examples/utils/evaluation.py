from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
from flax import nnx
import grain
from tqdm import tqdm

from gukno.utils.error_metrics import aggregate, fourier_nmse, h1_nmse, nmse

from examples.utils.conserved_quantities import conserved_quantity_error
from examples.utils.problem_specs import ProblemSpec, get_problem_spec


BASE_METRICS = (
    r"$L^2$",
    r"$H^1$",
    r"$\mathcal{F}^\text{low}$",
    r"$\mathcal{F}^\text{high}$",
)


def make_eval_time(u, t_end: float = 50.0):
    return jnp.linspace(0.0, t_end, u.shape[1] + 1)[1:]


def make_dataloader(
    problem: str,
    *,
    split: str = "test",
    batch_size: int = 15,
    steps: int | str | None = None,
    spatial_skips: int | None = None,
    temporal_skips: int | None = None,
    autotune: bool = True,
):
    spec = get_problem_spec(problem)
    module = spec.dataloaders_module
    kwargs = {
        "split": split,
        "batch_size": batch_size,
        "steps": spec.default_eval_steps if steps is None else steps,
        "autotune": autotune,
    }
    if spatial_skips is not None:
        kwargs["spatial_skips"] = spatial_skips
    if temporal_skips is not None:
        kwargs["temporal_skips"] = temporal_skips
    return module.get_dataloaders(**kwargs)


def _metric_names(spec: ProblemSpec):
    return BASE_METRICS + tuple(quantity.label for quantity in spec.conserved_quantities)


def _as_target_layout(preds, target):
    preds = jnp.asarray(preds)
    target = jnp.asarray(target)
    if preds.shape == target.shape:
        return preds

    if preds.ndim == target.ndim - 1 and target.shape[-1] == 1:
        preds = preds[..., None]
        if preds.shape == target.shape:
            return preds

    if preds.ndim == target.ndim and preds.shape[:2] == target.shape[:2]:
        channel_first_shape = preds.shape[:2] + (preds.shape[2],) + preds.shape[3:]
        if channel_first_shape == preds.shape and preds.shape[2] == target.shape[-1]:
            moved = jnp.moveaxis(preds, 2, -1)
            if moved.shape == target.shape:
                return moved

    raise ValueError(
        "model prediction returned shape "
        f"{preds.shape}, expected target-like shape {target.shape}."
    )


def predict_model(
    model,
    u0,
    t,
    target_shape=None,
    *,
    prediction_mode="inference",
    koopman_steps=None,
    repeat_steps=None,
):
    if model is not None and hasattr(model, "eval"):
        model.eval()
    if prediction_mode == "inference":
        if not hasattr(model, "inference"):
            raise AttributeError(f"{type(model).__name__} does not expose an inference(u0, t) method.")
        preds = model.inference(u0, t)
    elif prediction_mode == "call":
        if target_shape is None:
            raise ValueError("target_shape is required when prediction_mode='call'.")
        koopman_steps = target_shape[1] if koopman_steps is None else koopman_steps
        if repeat_steps is None:
            if target_shape[1] % koopman_steps != 0:
                raise ValueError("target trajectory length must be divisible by koopman_steps.")
            repeat_steps = target_shape[1] // koopman_steps
        preds = model(u0, koopman_steps=koopman_steps, repeat_steps=repeat_steps, sow=False)
    else:
        raise ValueError("prediction_mode must be 'inference' or 'call'.")
    if target_shape is not None:
        dummy_target = jnp.empty(target_shape, dtype=jnp.asarray(preds).dtype)
        preds = _as_target_layout(preds, dummy_target)
    return preds


def evaluate_model(
    model: nnx.Module,
    dataloader: grain.DatasetIterator,
    *,
    problem: str | ProblemSpec,
    aggregate_values: bool = True,
    use_tqdm: bool = False,
    inv_standardize_fn: Callable | None = None,
    max_batches: int | None = None,
    t_end: float | None = None,
    prediction_mode: str = "inference",
    prediction_kwargs: dict | None = None,
) -> dict[str, float] | dict[str, jnp.ndarray]:
    """Evaluate a model through either inference(u0, t) or direct model(...) rollout."""
    spec = get_problem_spec(problem) if isinstance(problem, str) else problem
    t_end = spec.inference_t_end if t_end is None else t_end
    if inv_standardize_fn is None:
        inv_standardize_fn = spec.make_inv_standardize_fn()

    if model is not None and hasattr(model, "eval"):
        model.eval()
    prediction_kwargs = {} if prediction_kwargs is None else prediction_kwargs

    metrics = None
    num_batches = 0
    iterator = iter(dataloader)
    iterator_for_loop = tqdm(iterator, leave=False, desc="Batches") if use_tqdm else iterator

    try:
        for batch in iterator_for_loop:
            if max_batches is not None and num_batches >= max_batches:
                break

            num_batches += 1
            u0, u = jax.device_put(batch)
            t = make_eval_time(u, t_end)

            if metrics is None:
                metrics = {metric: jnp.zeros((u.shape[1],)) for metric in _metric_names(spec)}

            preds = predict_model(
                model,
                u0,
                t,
                target_shape=u.shape,
                prediction_mode=prediction_mode,
                **prediction_kwargs,
            )
            u_pred = inv_standardize_fn(preds)
            u_target = inv_standardize_fn(u)
            u0_physical = inv_standardize_fn(u0)
            dx = spec.dx(u0_physical)

            spatial_axes = spec.spatial_axes
            reduce_axes = (0, -1)

            metrics[r"$L^2$"] += nmse(
                u_pred,
                u_target,
                axis=spatial_axes,
                dx=dx,
                periodic=spec.periodic,
            ).mean(reduce_axes)
            metrics[r"$H^1$"] += h1_nmse(
                u_pred,
                u_target,
                axis=spatial_axes,
                dx=dx,
                periodic=spec.periodic,
            ).mean(reduce_axes)
            metrics[r"$\mathcal{F}^\text{low}$"] += fourier_nmse(
                u_pred,
                u_target,
                axis=spatial_axes,
                dx=dx,
                modes_ratio=[0.0, 0.1],
            ).mean(reduce_axes)
            metrics[r"$\mathcal{F}^\text{high}$"] += fourier_nmse(
                u_pred,
                u_target,
                axis=spatial_axes,
                dx=dx,
                modes_ratio=[0.1, 1.0],
            ).mean(reduce_axes)

            for quantity in spec.conserved_quantities:
                axes = quantity.axes or spatial_axes
                metrics[quantity.label] += conserved_quantity_error(
                    quantity.fn,
                    u_pred,
                    u0_physical,
                    dx=dx,
                    axes=axes,
                ).mean(reduce_axes)
    finally:
        if hasattr(iterator, "close"):
            iterator.close()

    if num_batches == 0:
        raise ValueError("Dataloader produced zero batches during evaluation.")

    if aggregate_values:
        return jax.tree.map(
            lambda x: float(aggregate(jnp.sqrt(x / num_batches), method="geometric_mean")),
            metrics,
        )
    return jax.tree.map(lambda x: jnp.sqrt(x / num_batches), metrics)
