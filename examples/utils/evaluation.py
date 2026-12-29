from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial

import jax
import jax.numpy as jnp
from flax import nnx
import grain
from tqdm import tqdm

from gukno.utils.error_metrics import aggregate, fourier_nmse, h1_nmse, nmse

from examples.utils.conserved_quantities import conserved_quantity_error_terms
from examples.utils.problem_specs import ProblemSpec, get_problem_spec


BASE_METRICS = (
    r"$L^2$",
    r"$H^1$",
    r"$\mathcal{F}^\text{low}$",
    r"$\mathcal{F}^\text{high}$",
)


def make_eval_time(u, t_end: float = 50.0):
    return jnp.linspace(0.0, t_end, u.shape[1] + 1)[1:]


def _periodic_fourier_resample_axis(u, num_points: int, *, axis: int):
    """Spectrally resample one periodic spatial axis."""
    u = jnp.asarray(u)
    axis = axis % u.ndim
    current_points = u.shape[axis]
    if num_points <= 0:
        raise ValueError("num_points must be positive.")
    if num_points == current_points:
        return u
    if num_points < current_points:
        raise ValueError("This helper only supports upsampling.")

    spectrum = jnp.fft.fftshift(
        jnp.fft.fft(u, axis=axis),
        axes=axis,
    )
    total_padding = num_points - current_points
    left_padding = total_padding // 2
    right_padding = total_padding - left_padding
    padding = [(0, 0)] * u.ndim
    padding[axis] = (left_padding, right_padding)
    spectrum = jnp.pad(spectrum, padding)
    if current_points % 2 == 0:
        # The coarse Nyquist coefficient represents both signs. Split it
        # between +/- Nyquist on the finer grid, as in Fourier resampling.
        negative_index = num_points // 2 - current_points // 2
        positive_index = num_points // 2 + current_points // 2
        negative_slice = [slice(None)] * spectrum.ndim
        positive_slice = [slice(None)] * spectrum.ndim
        negative_slice[axis] = negative_index
        positive_slice[axis] = positive_index
        nyquist = spectrum[tuple(negative_slice)] / 2.0
        spectrum = spectrum.at[tuple(negative_slice)].set(nyquist)
        spectrum = spectrum.at[tuple(positive_slice)].set(nyquist)
    resampled = jnp.fft.ifft(
        jnp.fft.ifftshift(spectrum, axes=axis),
        axis=axis,
    )
    resampled = resampled * (num_points / current_points)
    if not jnp.issubdtype(u.dtype, jnp.complexfloating):
        resampled = resampled.real
    return resampled.astype(u.dtype)


def periodic_fourier_resample_1d(u, num_points: int):
    """Spectrally resample a periodic 1D state along its spatial axis."""
    return _periodic_fourier_resample_axis(u, num_points, axis=-2)


def _aligned_linear_resample_axis(u, num_points: int, *, axis: int):
    """Linearly upsample while retaining coarse samples at integer strides."""
    u = jnp.asarray(u)
    axis = axis % u.ndim
    current_points = u.shape[axis]
    if num_points <= 0:
        raise ValueError("num_points must be positive.")
    if num_points == current_points:
        return u
    if num_points < current_points or num_points % current_points != 0:
        raise ValueError(
            "Aligned interpolation requires an integer upsampling factor."
        )

    factor = num_points // current_points
    fine_indices = jnp.arange(num_points)
    lower = fine_indices // factor
    upper = jnp.minimum(lower + 1, current_points - 1)
    weight = (fine_indices % factor).astype(u.real.dtype) / factor
    weight_shape = [1] * u.ndim
    weight_shape[axis] = num_points
    weight = weight.reshape(weight_shape)
    lower_values = jnp.take(u, lower, axis=axis)
    upper_values = jnp.take(u, upper, axis=axis)
    return ((1.0 - weight) * lower_values + weight * upper_values).astype(u.dtype)


@partial(jax.jit, static_argnames=("spatial_shape", "periodic"))
def _resample_spatial_state(u, spatial_shape, *, periodic: bool):
    """Upsample every spatial axis of a channels-last PDE state."""
    u = jnp.asarray(u)
    if not spatial_shape:
        raise ValueError("spatial_shape must contain at least one axis.")
    if u.ndim != len(spatial_shape) + 2:
        raise ValueError(
            f"State shape {u.shape} is incompatible with "
            f"{len(spatial_shape)} spatial dimensions."
        )
    first_spatial_axis = u.ndim - len(spatial_shape) - 1
    resampled = u
    for offset, num_points in enumerate(spatial_shape):
        axis = first_spatial_axis + offset
        if periodic:
            resampled = _periodic_fourier_resample_axis(
                resampled,
                num_points,
                axis=axis,
            )
        else:
            resampled = _aligned_linear_resample_axis(
                resampled,
                num_points,
                axis=axis,
            )
    return resampled


def resample_spatial_state(u, spatial_shape, *, periodic: bool):
    """JIT-cached spatial resampling with shape/policy as static arguments."""
    spatial_shape = tuple(int(size) for size in spatial_shape)
    return _resample_spatial_state(
        u,
        spatial_shape,
        periodic=bool(periodic),
    )


def make_dataloader(
    problem: str,
    *,
    split: str = "test",
    batch_size: int = 15,
    steps: int | str | None = None,
    spatial_skips: int | None = None,
    temporal_skips: int | None = None,
    seed: int = 0,
):
    spec = get_problem_spec(problem)
    module = spec.dataloaders_module
    kwargs = {
        "split": split,
        "batch_size": batch_size,
        "steps": spec.default_eval_steps if steps is None else steps,
        "seed": seed,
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
    target_shape = (
        tuple(int(size) for size in target)
        if isinstance(target, (tuple, list))
        else tuple(jnp.shape(target))
    )
    if preds.shape == target_shape:
        return preds

    if preds.ndim == len(target_shape) - 1 and target_shape[-1] == 1:
        preds = preds[..., None]
        if preds.shape == target_shape:
            return preds

    if preds.ndim == len(target_shape) and preds.shape[:2] == target_shape[:2]:
        channel_first_shape = preds.shape[:2] + (preds.shape[2],) + preds.shape[3:]
        if channel_first_shape == preds.shape and preds.shape[2] == target_shape[-1]:
            moved = jnp.moveaxis(preds, 2, -1)
            if moved.shape == target_shape:
                return moved

    raise ValueError(
        "model prediction returned shape "
        f"{preds.shape}, expected target-like shape {target_shape}."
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
            repeat_steps = (
                target_shape[1] + koopman_steps - 1
            ) // koopman_steps
        preds = model(u0, koopman_steps=koopman_steps, repeat_steps=repeat_steps, sow=False)
        preds = preds[:, : target_shape[1]]
    else:
        raise ValueError("prediction_mode must be 'inference' or 'call'.")
    if target_shape is not None:
        preds = _as_target_layout(preds, target_shape)
    return preds


def _gukno_rollout_path_kwargs(model, t, *, block_dt: float | None = None):
    t = jnp.asarray(t)
    if t.ndim != 1 or t.shape[0] == 0:
        raise ValueError("t must be a non-empty one-dimensional array.")
    time_from_zero = jnp.concatenate(
        [jnp.zeros((1,), dtype=t.dtype), t],
        axis=0,
    )
    time_steps = jnp.diff(time_from_zero)
    if not bool(jnp.all(time_steps > 0.0)) or not bool(
        jnp.allclose(time_steps, time_steps[0])
    ):
        raise ValueError("Rollout-path comparison requires evenly spaced positive times.")

    fine_dt = float(time_steps[0])
    if block_dt is None:
        block_dt = float(model.dt_koop)
    block_dt = float(block_dt)
    if not jnp.isfinite(block_dt) or block_dt <= 0.0:
        raise ValueError("block_dt must be positive and finite.")
    if block_dt + 1e-7 < fine_dt:
        raise ValueError(
            f"block_dt ({block_dt}) cannot be smaller than the evaluation step ({fine_dt})."
        )

    return {
        "1-latent": {
            "dt_koop": fine_dt,
            "rollout_type": "physical",
        },
        "2-latent": {
            "dt_koop": float(model.dt),
            "rollout_type": "physical",
        },
        "block-latent": {
            "dt_koop": block_dt,
            "rollout_type": "physical",
        },
        "all-latent": {
            "rollout_type": "no_rollout",
        },
    }


def predict_gukno_rollout_paths(
    model,
    u0,
    t,
    target_shape=None,
    *,
    block_dt: float | None = None,
    path_names: Sequence[str] | None = None,
):
    """Predict with selected fine-step, block, or uninterrupted latent paths."""
    if model is not None and hasattr(model, "eval"):
        model.eval()

    path_kwargs = _gukno_rollout_path_kwargs(
        model,
        t,
        block_dt=block_dt,
    )
    if path_names is not None:
        requested_paths = tuple(path_names)
        if not requested_paths or len(set(requested_paths)) != len(
            requested_paths
        ):
            raise ValueError(
                "path_names must contain one or more distinct paths."
            )
        unknown_paths = set(requested_paths) - set(path_kwargs)
        if unknown_paths:
            raise ValueError(
                f"Unknown rollout paths: {sorted(unknown_paths)}."
            )
        path_kwargs = {
            name: path_kwargs[name]
            for name in requested_paths
        }
    predictions = {}
    for name, kwargs in path_kwargs.items():
        preds = model.inference(u0, t, **kwargs)
        if target_shape is not None:
            preds = _as_target_layout(preds, target_shape)
        predictions[name] = preds
    return predictions


def _predict_equidistant_gukno_path(
    model,
    u0,
    t,
    *,
    dt: float,
    path_kwargs,
):
    """Use a host-side regular-grid plan when the model exposes one."""
    if hasattr(model, "rollout_equidistant"):
        return model.rollout_equidistant(
            u0,
            num_steps=len(t),
            dt=dt,
            dt_koop=path_kwargs.get("dt_koop"),
            rollout_type=path_kwargs.get("rollout_type"),
        )
    return model.inference(u0, t, **path_kwargs)


def _empty_metric_series(spec: ProblemSpec, num_time_steps: int):
    metrics = {
        metric: jnp.zeros((num_time_steps,))
        for metric in BASE_METRICS
    }
    for quantity in spec.conserved_quantities:
        metrics[quantity.label] = {
            "numerator": jnp.zeros((num_time_steps,)),
            "denominator": jnp.zeros((num_time_steps,)),
        }
    return metrics


@partial(jax.jit, static_argnames=("spec",))
def _batch_metric_squares(
    *,
    spec: ProblemSpec,
    u_pred,
    u_target,
    u0_physical,
):
    dx = spec.dx(u0_physical)
    spatial_axes = spec.spatial_axes
    reduce_axes = (0, -1)

    metrics = {}
    metrics[r"$L^2$"] = nmse(
        u_pred,
        u_target,
        axis=spatial_axes,
        dx=dx,
        periodic=spec.periodic,
    ).mean(reduce_axes)
    metrics[r"$H^1$"] = h1_nmse(
        u_pred,
        u_target,
        axis=spatial_axes,
        dx=dx,
        periodic=spec.periodic,
    ).mean(reduce_axes)
    metrics[r"$\mathcal{F}^\text{low}$"] = fourier_nmse(
        u_pred,
        u_target,
        axis=spatial_axes,
        dx=dx,
        modes_ratio=[0.0, 0.1],
    ).mean(reduce_axes)
    metrics[r"$\mathcal{F}^\text{high}$"] = fourier_nmse(
        u_pred,
        u_target,
        axis=spatial_axes,
        dx=dx,
        modes_ratio=[0.1, 1.0],
    ).mean(reduce_axes)

    for quantity in spec.conserved_quantities:
        axes = quantity.axes or spatial_axes
        numerator, denominator = conserved_quantity_error_terms(
            quantity.fn,
            u_pred,
            u0_physical,
            dx=dx,
            axes=axes,
        )
        numerator = numerator.mean(reduce_axes)
        denominator = denominator.mean(reduce_axes)
        metrics[quantity.label] = {
            "numerator": numerator,
            "denominator": jnp.broadcast_to(denominator, numerator.shape),
        }
    return metrics


def _accumulate_metric_squares(
    metrics,
    *,
    spec: ProblemSpec,
    u_pred,
    u_target,
    u0_physical,
    sample_weight: int = 1,
):
    """Accumulate sample-weighted batch means from one fused metric kernel."""
    batch_metrics = _batch_metric_squares(
        spec=spec,
        u_pred=u_pred,
        u_target=u_target,
        u0_physical=u0_physical,
    )
    for name, value in batch_metrics.items():
        if isinstance(value, Mapping):
            for component, component_value in value.items():
                metrics[name][component] += component_value * sample_weight
        else:
            metrics[name] += value * sample_weight


def _finalize_metric_squares(metrics, normalizer: int, *, aggregate_values: bool):
    time_metrics = {}
    for name, value in metrics.items():
        if isinstance(value, Mapping):
            # Both components contain sample-weighted means, so their common
            # normalizer cancels. Reducing before dividing gives a stable
            # dataset-level nRMSE for signed conserved quantities.
            time_metrics[name] = jnp.sqrt(
                value["numerator"] / value["denominator"]
            )
        else:
            time_metrics[name] = jnp.sqrt(value / normalizer)
    if not aggregate_values:
        return time_metrics
    return jax.tree.map(
        lambda x: float(aggregate(x, method="geometric_mean")),
        time_metrics,
    )


def _align_fine_prediction(prediction, target):
    """Downsample a fine trajectory to aligned target time/spatial grids."""
    prediction = jnp.asarray(prediction)
    target = jnp.asarray(target)
    if prediction.ndim != target.ndim:
        raise ValueError(
            f"Prediction rank {prediction.ndim} does not match target rank "
            f"{target.ndim}."
        )
    for axis in range(1, target.ndim - 1):
        current_size = prediction.shape[axis]
        target_size = target.shape[axis]
        if current_size == target_size:
            continue
        if current_size < target_size or current_size % target_size != 0:
            raise ValueError(
                f"Prediction axis {axis} has size {current_size}, which cannot "
                f"be downsampled exactly to target size {target_size}."
            )
        factor = current_size // target_size
        slices = [slice(None)] * prediction.ndim
        slices[axis] = (
            slice(factor - 1, None, factor)
            if axis == 1
            else slice(0, None, factor)
        )
        prediction = prediction[tuple(slices)]
    return _as_target_layout(prediction, target)


def evaluate_gukno_boundary_metrics(
    model: nnx.Module,
    dataloader,
    *,
    block_steps: int | Sequence[int],
    use_tqdm: bool = False,
    max_batches: int | None = None,
):
    """Summarize physical decode/re-encode discontinuities.

    This diagnostic intentionally uses only initial states and the model's
    own rollout. It therefore remains target-free and cannot affect the
    optimization objective. A scalar preserves the historical
    ``block_latent``/``one_latent`` labels. A sequence reports every distinct
    requested interval as ``physical_<steps>`` and is used by training to
    instrument all active supervised block sizes.
    """
    if not hasattr(model, "rollout_boundary_metrics"):
        raise AttributeError(
            "Boundary instrumentation requires rollout_boundary_metrics()."
        )
    if model is not None and hasattr(model, "eval"):
        model.eval()

    if isinstance(block_steps, int):
        if block_steps <= 0:
            raise ValueError("block_steps must be positive.")
        path_steps = {
            "block_latent": int(block_steps),
            "one_latent": 1,
        }
    else:
        requested_steps = tuple(dict.fromkeys(int(step) for step in block_steps))
        if not requested_steps or any(step <= 0 for step in requested_steps):
            raise ValueError("block_steps must contain positive integers.")
        path_steps = {
            f"physical_{step}": step
            for step in sorted(set((1, *requested_steps)))
        }
    totals = {}
    maxima = {}
    counts = {}
    num_batches = 0
    iterator = iter(dataloader)
    iterator_for_loop = (
        tqdm(iterator, leave=False, desc="Rollout boundaries")
        if use_tqdm
        else iterator
    )
    try:
        for batch in iterator_for_loop:
            if max_batches is not None and num_batches >= max_batches:
                break
            num_batches += 1
            u0, target = jax.device_put(batch)
            num_steps = int(target.shape[1])
            for path_name, koopman_steps in path_steps.items():
                repeat_steps = (num_steps + koopman_steps - 1) // koopman_steps
                boundary_metrics = model.rollout_boundary_metrics(
                    u0,
                    koopman_steps=koopman_steps,
                    repeat_steps=repeat_steps,
                    dt=float(model.dt),
                )
                for metric_name, values in boundary_metrics.items():
                    if values.size == 0:
                        continue
                    key = f"{path_name}/{metric_name}"
                    value_sum = jnp.sum(values)
                    value_max = jnp.max(values)
                    totals[key] = totals.get(key, 0.0) + value_sum
                    maxima[key] = (
                        value_max
                        if key not in maxima
                        else jnp.maximum(maxima[key], value_max)
                    )
                    counts[key] = counts.get(key, 0) + int(values.size)
    finally:
        if hasattr(iterator, "close"):
            iterator.close()

    if num_batches == 0:
        raise ValueError("Dataloader produced zero batches during evaluation.")
    return {
        summary_key: float(jax.device_get(value))
        for key in totals
        for summary_key, value in (
            (f"{key}/mean", totals[key] / counts[key]),
            (f"{key}/max", maxima[key]),
        )
    }


@partial(jax.jit, static_argnames=("bands",))
def _phase_band_sums(prediction, target, *, bands):
    """Per-time/band energy-weighted squared phase error (radians), and weight."""
    from gukno.networks.autoencoders.fourier_frame import fourier_band_index

    p = jnp.fft.fft(prediction, axis=-2)
    y = jnp.fft.fft(target, axis=-2)
    cross = p * y.conj()
    # Phase is undefined for a missing prediction; assign quadrature error.
    # A zero target contributes zero weight regardless of prediction.
    angle = jnp.where(jnp.abs(p) > 0, jnp.angle(cross), jnp.pi / 2)
    energy = jnp.abs(y) ** 2
    masks = jax.nn.one_hot(fourier_band_index(y.shape[-2], bands, True), bands)
    return tuple(jnp.einsum("btkc,kj->tj", x, masks) for x in (energy * angle**2, energy))


def evaluate_gukno_rollout_paths(
    model: nnx.Module,
    dataloader,
    *,
    problem: str | ProblemSpec,
    block_dt: float,
    aggregate_values: bool = True,
    use_tqdm: bool = False,
    inv_standardize_fn: Callable | None = None,
    max_batches: int | None = None,
    t_end: float | None = None,
    resolution_factor: int = 2,
    path_microbatch_sizes: Mapping[str, int | None] | None = None,
    path_names: Sequence[str] | None = None,
    phase_bands: int = 0,
):
    """Evaluate selected rollout paths over a dataset and chosen grid scale."""
    spec = get_problem_spec(problem) if isinstance(problem, str) else problem
    if spec.spatial_dims not in (1, 2):
        raise ValueError("Rollout-path evaluation supports 1D/2D PDEs.")
    if resolution_factor <= 0:
        raise ValueError("resolution_factor must be positive.")
    if phase_bands and (spec.spatial_dims != 1 or phase_bands < 2 or phase_bands % 2):
        raise ValueError("Phase bands require a 1D grid and a positive even band count.")
    t_end = spec.inference_t_end if t_end is None else t_end
    if inv_standardize_fn is None:
        inv_standardize_fn = spec.make_inv_standardize_fn()

    if model is not None and hasattr(model, "eval"):
        model.eval()

    metrics = None
    num_batches = 0
    path_num_samples = None
    fine_t = None
    coarse_t = None
    path_kwargs = None
    iterator = iter(dataloader)
    iterator_for_loop = tqdm(iterator, leave=False, desc="Rollout paths") if use_tqdm else iterator

    try:
        for batch in iterator_for_loop:
            if max_batches is not None and num_batches >= max_batches:
                break

            num_batches += 1
            u0, u = jax.device_put(batch)
            fine_spatial_shape = tuple(
                resolution_factor * size
                for size in u0.shape[1:-1]
            )
            u0_fine = resample_spatial_state(
                u0,
                fine_spatial_shape,
                periodic=spec.periodic,
            )
            if metrics is None:
                fine_t = jnp.linspace(
                    0.0,
                    t_end,
                    resolution_factor * u.shape[1] + 1,
                )[1:]
                coarse_t = fine_t[resolution_factor - 1 :: resolution_factor]
                path_kwargs = _gukno_rollout_path_kwargs(
                    model,
                    fine_t,
                    block_dt=block_dt,
                )
                if path_names is not None:
                    requested_paths = tuple(path_names)
                    if not requested_paths or len(set(requested_paths)) != len(
                        requested_paths
                    ):
                        raise ValueError(
                            "path_names must contain one or more distinct paths."
                        )
                    unknown_paths = set(requested_paths) - set(path_kwargs)
                    if unknown_paths:
                        raise ValueError(
                            f"Unknown rollout paths: {sorted(unknown_paths)}."
                        )
                    path_kwargs = {
                        path_name: path_kwargs[path_name]
                        for path_name in requested_paths
                    }
                metrics = {
                    path_name: _empty_metric_series(spec, u.shape[1])
                    for path_name in path_kwargs
                }
                path_num_samples = {path_name: 0 for path_name in path_kwargs}

            u_target = inv_standardize_fn(u)
            u0_physical = inv_standardize_fn(u0)
            assert fine_t is not None
            assert coarse_t is not None
            assert path_kwargs is not None
            assert path_num_samples is not None
            for path_name, kwargs in path_kwargs.items():
                # Only 1-latent needs the intermediate half-step states: they
                # become physical re-encoding boundaries. The other policies
                # have identical target-grid endpoints when queried directly,
                # avoiding outputs that would immediately be discarded.
                query_t = fine_t if path_name == "1-latent" else coarse_t
                query_dt = (
                    float(t_end) / (resolution_factor * u.shape[1])
                    if path_name == "1-latent"
                    else float(t_end) / u.shape[1]
                )
                configured_microbatch = (
                    None
                    if path_microbatch_sizes is None
                    else path_microbatch_sizes.get(path_name)
                )
                microbatch_size = (
                    u0_fine.shape[0]
                    if configured_microbatch is None or configured_microbatch <= 0
                    else min(int(configured_microbatch), u0_fine.shape[0])
                )
                for start in range(0, u0_fine.shape[0], microbatch_size):
                    stop = min(start + microbatch_size, u0_fine.shape[0])
                    prediction = _predict_equidistant_gukno_path(
                        model,
                        u0_fine[start:stop],
                        query_t,
                        dt=query_dt,
                        path_kwargs=kwargs,
                    )
                    aligned_prediction = _align_fine_prediction(
                        prediction,
                        u[start:stop],
                    )
                    u_pred = inv_standardize_fn(aligned_prediction)
                    sample_count = stop - start
                    _accumulate_metric_squares(
                        metrics[path_name],
                        spec=spec,
                        u_pred=u_pred,
                        u_target=u_target[start:stop],
                        u0_physical=u0_physical[start:stop],
                        sample_weight=sample_count,
                    )
                    if phase_bands:
                        num, den = _phase_band_sums(u_pred, u_target[start:stop], bands=phase_bands)
                        for j in range(phase_bands):
                            band = metrics[path_name].setdefault(f"phase_rms_band_{j}", {
                                "numerator": 0., "denominator": jnp.finfo(den.dtype).tiny,
                            })
                            band["numerator"] += num[:, j]
                            band["denominator"] += den[:, j]
                    path_num_samples[path_name] += sample_count
    finally:
        if hasattr(iterator, "close"):
            iterator.close()

    if num_batches == 0:
        raise ValueError("Dataloader produced zero batches during evaluation.")

    return {
        path_name: _finalize_metric_squares(
            path_metrics,
            path_num_samples[path_name],
            aggregate_values=aggregate_values,
        )
        for path_name, path_metrics in metrics.items()
    }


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
    num_samples = 0
    iterator = iter(dataloader)
    iterator_for_loop = tqdm(iterator, leave=False, desc="Batches") if use_tqdm else iterator

    try:
        for batch in iterator_for_loop:
            if max_batches is not None and num_batches >= max_batches:
                break

            num_batches += 1
            u0, u = jax.device_put(batch)
            sample_count = int(u.shape[0])
            num_samples += sample_count
            t = make_eval_time(u, t_end)

            if metrics is None:
                metrics = _empty_metric_series(spec, u.shape[1])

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
            _accumulate_metric_squares(
                metrics,
                spec=spec,
                u_pred=u_pred,
                u_target=u_target,
                u0_physical=u0_physical,
                sample_weight=sample_count,
            )
    finally:
        if hasattr(iterator, "close"):
            iterator.close()

    if num_batches == 0:
        raise ValueError("Dataloader produced zero batches during evaluation.")

    return _finalize_metric_squares(
        metrics,
        num_samples,
        aggregate_values=aggregate_values,
    )
