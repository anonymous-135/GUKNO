from __future__ import annotations

from collections import OrderedDict
import math

import jax
import jax.numpy as jnp

from gukno.loss_fns.reconstruction import uses_reconstruction
from gukno.utils.error_metrics import mse, nmse
from gukno.loss_fns.stability import METRIC_NAMES as STABILITY_METRICS, make_stability_regularizer
from gukno.utils.rollout_schedules import (
    parse_rollout_compositions,
    rollout_schedule_label,
    sample_rollout_cut_mask,
)


_ERROR_METRICS = {
    "mse": mse,
    "nmse": nmse,
}

_GRAM_REGULARIZERS = {
    "none",
    "condition",
    "logdet",
    "trace",
    "logdet_divergence",
}

_OBSERVABLE_GRAM_MODES = {
    "none",
    "mean",
    "fourier",
    "pointwise",
}

_RANK_PENALTIES = {"participation", "logdet"}

_INVARIANT_REGULARIZERS = {
    "none",
    "inactive_drift",
    "action_drift",
}

_LATENT_CYCLE_PROJECTORS = {
    "online",
    "ema",
    "ema_stop_target",
}


def _empirical_observable_gram(
    latent,
    *,
    mode: str,
    spatial_dims: int,
    max_mode: int,
    shrinkage: float,
    centered: bool = False,
):
    """Estimate a weak-observable Gram from function latents.

    ``mean`` uses the literal spatial-integral observable. ``fourier`` treats
    each retained signed low-frequency coefficient as a weak functional and
    pools their outer products. ``pointwise`` pools the outer products of the
    latent vector ``z(x)`` over every grid point, which is the Gram of the
    pointwise Koopman operator (and the one calibrated for ``G``). The leading batch and trajectory axes are
    samples; spatial axes are never confused with time. By default this is
    the uncentered inner-product Gram; ``centered=True`` instead measures the
    covariance of observable variation.
    """
    if mode not in _OBSERVABLE_GRAM_MODES - {"none"}:
        raise ValueError("Empirical Gram mode must be 'mean' or 'fourier'.")
    if not hasattr(latent, "ndim"):
        raise ValueError(
            "Observable Grams currently require a function-latent array."
        )
    if spatial_dims <= 0 or latent.ndim < spatial_dims + 2:
        raise ValueError(
            "Function latents must contain batch, spatial, and channel axes."
        )

    spatial_axes = tuple(
        range(latent.ndim - spatial_dims - 1, latent.ndim - 1)
    )
    if mode == "mean":
        observables = jnp.mean(latent, axis=spatial_axes)
    elif mode == "pointwise":
        observables = latent
    else:
        if max_mode < 0:
            raise ValueError("observable_rank_max_mode must be non-negative.")
        coefficients = jnp.fft.fftn(
            latent,
            axes=spatial_axes,
            norm="ortho",
        )
        coefficients = jnp.fft.fftshift(coefficients, axes=spatial_axes)
        index = [slice(None)] * latent.ndim
        for axis in spatial_axes:
            resolution = latent.shape[axis]
            if 2 * max_mode + 1 > resolution:
                raise ValueError(
                    "observable_rank_max_mode selects more signed Fourier modes "
                    f"than spatial resolution {resolution}."
                )
            center = resolution // 2
            index[axis] = slice(center - max_mode, center + max_mode + 1)
        observables = coefficients[tuple(index)]

    samples = observables.reshape(-1, observables.shape[-1])
    if centered:
        samples = samples - jnp.mean(samples, axis=0, keepdims=True)
    covariance = samples.conj().T @ samples / samples.shape[0]
    if not jnp.iscomplexobj(latent):
        # The complex Fourier representation of a real field is equivalent to
        # a real sine/cosine probe bank. Its pooled covariance is real.
        covariance = covariance.real
    covariance = 0.5 * (covariance + covariance.T.conj())
    dimension = covariance.shape[-1]
    isotropic_scale = jnp.trace(covariance).real / dimension
    covariance = (
        (1.0 - shrinkage) * covariance
        + shrinkage
        * isotropic_scale.astype(covariance.dtype)
        * jnp.eye(dimension, dtype=covariance.dtype)
    )
    return covariance


def _observable_rank_regularization(
    latent,
    *,
    mode: str,
    spatial_dims: int,
    max_mode: int,
    centered: bool,
    target_rank: float,
    penalty: str = "participation",
    logdet_floor: float = 0.1,
):
    """Penalize an encoder dictionary whose empirical Gram has low rank.

    ``penalty="participation"`` is a hinge on the participation rank; it has
    a vanishing gradient at exact collapse (a rank-one Gram is a stationary
    point of the participation ratio). ``penalty="logdet"`` instead
    minimizes ``-mean log eig(G/mean eig + eps I)`` with a hinge at the level
    a Gram of rank ``target_rank`` would give, which pushes collapsed
    directions open with a nonzero gradient. ``logdet_floor`` is the
    eigenvalue, relative to the mean eigenvalue, below which a direction
    counts as empty. Tie it to ``1 / condition_max`` of the calibrated Gram:
    that Gram's isotropic loading hides every direction below about that
    fraction of the largest variance.

    Unlike Gram-factor priors and stopped-target moment matching, this
    statistic remains connected to ``latent`` so its gradients update the
    encoder observables. The participation rank uses only traces and a
    Frobenius norm; no eigendecomposition is required in the training step.
    """
    gram = _empirical_observable_gram(
        latent,
        mode=mode,
        spatial_dims=spatial_dims,
        max_mode=max_mode,
        shrinkage=0.0,
        centered=centered,
    )
    dimension = gram.shape[-1]
    if target_rank > dimension:
        raise ValueError(
            "loss_fn.observable_rank_target cannot exceed the observable "
            f"dimension ({dimension})."
        )
    trace = jnp.trace(gram).real
    squared_frobenius = jnp.sum(jnp.abs(gram) ** 2)
    tiny = jnp.finfo(trace.dtype).tiny
    effective_rank = trace**2 / jnp.maximum(squared_frobenius, tiny)
    effective_rank = jnp.minimum(effective_rank, float(dimension))
    if penalty == "logdet":
        normalized = gram * (
            dimension / jnp.maximum(trace, tiny)
        ).astype(gram.dtype)
        regularized = normalized + logdet_floor * jnp.eye(
            dimension, dtype=gram.dtype
        )
        factor = jnp.linalg.cholesky(regularized)
        mean_log_eigenvalue = (
            2.0 * jnp.sum(jnp.log(jnp.abs(jnp.diagonal(factor)))) / dimension
        )
        # A Gram with target_rank equal eigenvalues (and zeros elsewhere)
        # sits at this level; nothing is charged beyond it.
        reference = (
            (target_rank / dimension)
            * jnp.log(dimension / target_rank + logdet_floor)
            + (1.0 - target_rank / dimension) * jnp.log(logdet_floor)
        )
        shortfall = jax.nn.relu(reference - mean_log_eigenvalue)
        return shortfall / jnp.abs(jnp.log(logdet_floor)), effective_rank
    relative_deficit = jax.nn.relu(target_rank - effective_rank) / target_rank
    return relative_deficit**2, effective_rank


def _inactive_drift_regularization(
    model,
    latent,
    *,
    min_variance_ratio: float,
    noncollapse_weight: float,
):
    """Score inactive-coordinate drift on encoded true trajectories.

    The within-trajectory variance is normalized by between-trajectory
    variance. A second scale-free term prevents the selected subspace from
    becoming constant across all initial conditions.
    """
    koopman = getattr(model, "koopman", None)
    if koopman is None or not all(
        hasattr(koopman, name)
        for name in ("aggregation_fn", "inactive_coordinates", "R")
    ):
        raise ValueError(
            "inactive_drift requires a rank-factorized Koopman matrix with "
            "inactive coordinates."
        )
    if not hasattr(latent, "ndim"):
        raise ValueError(
            "inactive_drift currently requires a function-latent array."
        )

    context = koopman.aggregation_fn(latent)
    if context.ndim < 3:
        raise ValueError(
            "inactive_drift expects leading batch and trajectory axes."
        )
    inactive = koopman.inactive_coordinates(context)
    whitened = koopman.R.encode(context)

    trajectory_mean = jnp.mean(inactive, axis=1)
    within_variance = jnp.mean(
        jnp.abs(inactive - trajectory_mean[:, None]) ** 2
    )
    between_variance = jnp.mean(
        jnp.abs(trajectory_mean - jnp.mean(trajectory_mean, axis=0)) ** 2
    )
    total_trajectory_mean = jnp.mean(whitened, axis=1)
    total_between_variance = jnp.mean(
        jnp.abs(
            total_trajectory_mean - jnp.mean(total_trajectory_mean, axis=0)
        )
        ** 2
    )

    eps = jnp.finfo(within_variance.dtype).eps
    drift_ratio = within_variance / jax.lax.stop_gradient(
        jnp.maximum(between_variance, eps)
    )
    variance_ratio = between_variance / jax.lax.stop_gradient(
        jnp.maximum(total_between_variance, eps)
    )
    if min_variance_ratio > 0.0:
        normalized_shortfall = jnp.maximum(
            1.0 - variance_ratio / min_variance_ratio,
            0.0,
        )
        noncollapse_loss = normalized_shortfall**2
    else:
        noncollapse_loss = jnp.zeros_like(drift_ratio)
    loss = drift_ratio + noncollapse_weight * noncollapse_loss
    return (
        loss,
        drift_ratio,
        noncollapse_loss,
        within_variance,
        between_variance,
        variance_ratio,
    )


def _action_drift_regularization(
    model,
    latent,
    *,
    min_variance_ratio: float,
    noncollapse_weight: float,
    frequency_weight: float,
):
    """Make learned actions constant within, but diverse across, trajectories.

    ``latent`` is produced by the online encoder so this objective trains the
    observable dictionary as well as the Gram and Stiefel factors.  The
    optional frequency term directly checks the Lusch-style requirement that
    the action-conditioned spectrum be constant on each trajectory.
    """
    actions = model.active_actions(latent)
    if actions.ndim < 3:
        raise ValueError(
            "action_drift expects leading batch and trajectory axes."
        )

    trajectory_mean = jnp.mean(actions, axis=1)
    within_variance = jnp.mean(
        jnp.abs(actions - trajectory_mean[:, None]) ** 2
    )
    action_scale = jnp.mean(jnp.abs(actions) ** 2)
    eps = jnp.finfo(within_variance.dtype).eps
    drift_ratio = within_variance / jax.lax.stop_gradient(
        jnp.maximum(action_scale, eps)
    )

    between_variance = jnp.mean(
        jnp.abs(trajectory_mean - jnp.mean(trajectory_mean, axis=0)) ** 2
    )
    between_scale = jnp.mean(jnp.abs(trajectory_mean) ** 2)
    variance_ratio = between_variance / jax.lax.stop_gradient(
        jnp.maximum(between_scale, eps)
    )
    if min_variance_ratio > 0.0:
        normalized_shortfall = jnp.maximum(
            1.0 - variance_ratio / min_variance_ratio,
            0.0,
        )
        noncollapse_loss = normalized_shortfall**2
    else:
        noncollapse_loss = jnp.zeros_like(drift_ratio)

    frequencies = model.spectral_context(latent)
    if frequencies is None or not hasattr(frequencies, "ndim"):
        raise ValueError(
            "action_drift requires a factorized Koopman eigenvalue network."
        )
    frequency_mean = jnp.mean(frequencies, axis=1)
    frequency_within_variance = jnp.mean(
        jnp.abs(frequencies - frequency_mean[:, None]) ** 2
    )
    frequency_scale = jnp.mean(jnp.abs(frequencies) ** 2)
    frequency_drift_ratio = frequency_within_variance / jax.lax.stop_gradient(
        jnp.maximum(frequency_scale, eps)
    )

    loss = (
        drift_ratio
        + noncollapse_weight * noncollapse_loss
        + frequency_weight * frequency_drift_ratio
    )
    return (
        loss,
        drift_ratio,
        noncollapse_loss,
        within_variance,
        between_variance,
        variance_ratio,
        frequency_drift_ratio,
        frequency_within_variance,
    )


def _gram_condition_number(model):
    """Return the spectral condition number of the learned Gram matrix."""
    gram_factor = getattr(getattr(model, "koopman", None), "R", None)
    if gram_factor is None or not hasattr(gram_factor, "gram_matrix"):
        raise ValueError(
            "Gram conditioning requires a learned Cholesky Gram matrix "
            "(arch.gram_matrix=True)."
        )
    eigenvalues = jnp.linalg.eigvalsh(gram_factor.gram_matrix).real
    largest = jnp.max(eigenvalues)
    eps = jnp.finfo(eigenvalues.dtype).eps * jnp.maximum(largest, 1.0)
    smallest = jnp.maximum(jnp.min(eigenvalues), eps)
    return largest / smallest


def _gram_regularization(
    model,
    regularizer: str,
    *,
    max_condition: float = 100.0,
):
    """Return a dimension-normalized Gram penalty and diagnostics."""
    gram_factor = getattr(getattr(model, "koopman", None), "R", None)
    if gram_factor is None or not all(
        hasattr(gram_factor, name)
        for name in ("dim", "gram_statistics")
    ):
        raise ValueError(
            f"Gram regularizer {regularizer!r} requires a learned Cholesky "
            "Gram matrix (arch.gram_matrix=True)."
        )

    dimension = jnp.asarray(gram_factor.dim, dtype=jnp.float32)
    gram_logdet, gram_trace = gram_factor.gram_statistics()
    mean_log_eigenvalue = gram_logdet / dimension
    mean_eigenvalue = gram_trace / dimension
    if regularizer == "condition":
        condition_number = _gram_condition_number(model)
        log_excess = jnp.maximum(
            jnp.log(condition_number) - math.log(max_condition),
            0.0,
        )
        penalty = log_excess**2
    elif regularizer == "logdet":
        penalty = mean_log_eigenvalue**2
    elif regularizer == "trace":
        penalty = (mean_eigenvalue - 1.0) ** 2
    elif regularizer == "logdet_divergence":
        # D_ld(G, I) / d = (tr(G) - log det(G) - d) / d.
        penalty = jnp.maximum(
            mean_eigenvalue - mean_log_eigenvalue - 1.0,
            0.0,
        )
    else:  # pragma: no cover - validated when the closure is constructed.
        raise ValueError(f"Unknown Gram regularizer {regularizer!r}.")
    return penalty, mean_log_eigenvalue, mean_eigenvalue


def _latent_image_consistency(
    model,
    u_0,
    *,
    horizons: tuple[int, ...],
    projector_model=None,
    stop_target: bool = False,
):
    """Penalize Koopman states that leave the encoder--decoder image.

    GUKNO's injective lift guarantees ``D(E(u)) = u`` but not
    ``E(D(z)) = z`` for arbitrary evolved latents. This loss directly scores
    the latter projection residual at selected latent horizons.
    """
    if not horizons or any(horizon <= 0 for horizon in horizons):
        raise ValueError("latent cycle horizons must be positive integers.")
    dt = getattr(model, "dt", None)
    if dt is None:
        raise ValueError("Latent image consistency requires model.dt.")

    encoded = model.encode(u_0)
    projector_model = model if projector_model is None else projector_model
    resolution = u_0.shape[-int(model.spatial_dims) - 1 : -1]
    losses = []
    for horizon in horizons:
        evolved = model.evolve_latent(encoded, horizon * dt)
        projected = projector_model.encode(
            projector_model.decode(evolved, resolution=resolution)
        )
        if stop_target:
            projected = jax.lax.stop_gradient(projected)
        residual = jnp.mean(jnp.abs(projected - evolved) ** 2)
        scale = jax.lax.stop_gradient(jnp.mean(jnp.abs(evolved) ** 2))
        eps = jnp.finfo(residual.dtype).eps
        losses.append(residual / jnp.maximum(scale, eps))
    return jnp.mean(jnp.stack(losses))


def _default_rollout_paths(total_steps: int) -> tuple[tuple[int, ...], ...]:
    uninterrupted = (total_steps,)
    stepwise = (1,) * total_steps
    if uninterrupted == stepwise:
        return (uninterrupted,)
    return uninterrupted, stepwise


def _horizon_mse(a, b):
    # Keep only the trajectory axis. Do not take ratios per grid point.
    return jnp.mean(jnp.abs(a - b) ** 2, axis=(0, *range(2, b.ndim)))


def loss_fn_gukno(config):
    """Build the GUKNO loss; the encoder type decides on reconstruction."""
    include_reconstruction = uses_reconstruction(config)
    loss_config = config.loss_fn
    stability_regularizer, stability_requires_rng = make_stability_regularizer(loss_config)
    gram_spectral_normalize = bool(
        getattr(getattr(config, "arch", None), "gram_spectral_normalize", False)
    )
    total_steps = int(config.dataloader.num_steps)
    if total_steps <= 0:
        raise ValueError("config.dataloader.num_steps must be positive.")

    motion_horizons = tuple(int(v) for v in str(
        getattr(loss_config, "latent_motion_horizons", "")
    ).split(",") if v.strip())
    if len(set(motion_horizons)) != len(motion_horizons) or any(
        not 1 <= h <= total_steps for h in motion_horizons
    ):
        raise ValueError("latent_motion_horizons must be distinct horizons within the trajectory.")
    motion_floor = float(getattr(loss_config, "latent_motion_floor", 1e-8))
    if not math.isfinite(motion_floor) or motion_floor <= 0:
        raise ValueError("latent_motion_floor must be finite and positive.")

    lift_reconstruction_weight = float(
        getattr(loss_config, "lift_reconstruction_weight", 0.0)
    )
    if (
        not math.isfinite(lift_reconstruction_weight)
        or lift_reconstruction_weight < 0.0
    ):
        raise ValueError(
            "loss_fn.lift_reconstruction_weight must be finite and "
            "non-negative."
        )

    gram_regularizer = str(
        getattr(loss_config, "gram_regularizer", "none")
    ).lower()
    if gram_regularizer not in _GRAM_REGULARIZERS:
        supported = ", ".join(sorted(_GRAM_REGULARIZERS))
        raise ValueError(
            f"loss_fn.gram_regularizer must be one of: {supported}."
        )
    gram_regularizer_weight = float(
        getattr(loss_config, "gram_regularizer_weight", 0.0)
    )
    if not math.isfinite(gram_regularizer_weight) or gram_regularizer_weight < 0.0:
        raise ValueError(
            "loss_fn.gram_regularizer_weight must be finite and non-negative."
        )
    gram_condition_max = float(
        getattr(loss_config, "gram_condition_max", 100.0)
    )
    if not math.isfinite(gram_condition_max) or gram_condition_max < 1.0:
        raise ValueError(
            "loss_fn.gram_condition_max must be finite and at least one."
        )

    latent_cycle_horizons_raw = str(
        getattr(loss_config, "latent_cycle_horizons", "")
    ).strip()
    latent_cycle_horizons = (
        tuple(
            int(value.strip())
            for value in latent_cycle_horizons_raw.split(",")
            if value.strip()
        )
        if latent_cycle_horizons_raw
        else ()
    )
    if any(horizon <= 0 for horizon in latent_cycle_horizons):
        raise ValueError(
            "loss_fn.latent_cycle_horizons must contain positive integers."
        )
    if len(set(latent_cycle_horizons)) != len(latent_cycle_horizons):
        raise ValueError(
            "loss_fn.latent_cycle_horizons must not contain duplicates."
        )
    latent_cycle_weight = float(
        getattr(loss_config, "latent_cycle_weight", 0.0)
    )
    if not math.isfinite(latent_cycle_weight) or latent_cycle_weight < 0.0:
        raise ValueError(
            "loss_fn.latent_cycle_weight must be finite and non-negative."
        )
    if bool(latent_cycle_horizons) != (latent_cycle_weight > 0.0):
        raise ValueError(
            "loss_fn.latent_cycle_horizons and a positive "
            "loss_fn.latent_cycle_weight must be configured together."
        )
    latent_cycle_projector = str(
        getattr(loss_config, "latent_cycle_projector", "online")
    ).lower()
    if latent_cycle_projector not in _LATENT_CYCLE_PROJECTORS:
        supported = ", ".join(sorted(_LATENT_CYCLE_PROJECTORS))
        raise ValueError(
            f"loss_fn.latent_cycle_projector must be one of: {supported}."
        )

    observable_rank_mode = str(
        getattr(loss_config, "observable_rank_mode", "none")
    ).lower()
    if observable_rank_mode not in _OBSERVABLE_GRAM_MODES:
        supported = ", ".join(sorted(_OBSERVABLE_GRAM_MODES))
        raise ValueError(
            f"loss_fn.observable_rank_mode must be one of: {supported}."
        )
    observable_rank_weight = float(
        getattr(loss_config, "observable_rank_weight", 0.0)
    )
    if (
        not math.isfinite(observable_rank_weight)
        or observable_rank_weight < 0.0
    ):
        raise ValueError(
            "loss_fn.observable_rank_weight must be finite and non-negative."
        )
    if observable_rank_mode == "none" and observable_rank_weight != 0.0:
        raise ValueError(
            "loss_fn.observable_rank_weight must be zero when "
            "observable_rank_mode='none'."
        )
    if observable_rank_mode != "none" and observable_rank_weight <= 0.0:
        raise ValueError(
            "An active loss_fn.observable_rank_mode requires a positive "
            "loss_fn.observable_rank_weight."
        )
    observable_rank_target = float(
        getattr(loss_config, "observable_rank_target", 32.0)
    )
    if (
        not math.isfinite(observable_rank_target)
        or observable_rank_target <= 0.0
    ):
        raise ValueError(
            "loss_fn.observable_rank_target must be finite and positive."
        )
    observable_rank_centered = bool(
        getattr(loss_config, "observable_rank_centered", False)
    )
    observable_rank_logdet_floor = float(
        getattr(loss_config, "observable_rank_logdet_floor", 0.1)
    )
    if not 0.0 < observable_rank_logdet_floor < 1.0:
        raise ValueError(
            "loss_fn.observable_rank_logdet_floor must lie in (0, 1)."
        )
    observable_rank_penalty = str(
        getattr(loss_config, "observable_rank_penalty", "participation")
    )
    if observable_rank_penalty not in _RANK_PENALTIES:
        raise ValueError(
            "loss_fn.observable_rank_penalty must be one of: "
            + ", ".join(sorted(_RANK_PENALTIES))
            + "."
        )
    observable_rank_max_mode = int(
        getattr(loss_config, "observable_rank_max_mode", 4)
    )
    if observable_rank_max_mode < 0:
        raise ValueError(
            "loss_fn.observable_rank_max_mode must be non-negative."
        )

    invariant_regularizer = str(
        getattr(loss_config, "invariant_regularizer", "none")
    ).lower()
    if invariant_regularizer not in _INVARIANT_REGULARIZERS:
        supported = ", ".join(sorted(_INVARIANT_REGULARIZERS))
        raise ValueError(
            f"loss_fn.invariant_regularizer must be one of: {supported}."
        )
    invariant_regularizer_weight = float(
        getattr(loss_config, "invariant_regularizer_weight", 0.0)
    )
    if (
        not math.isfinite(invariant_regularizer_weight)
        or invariant_regularizer_weight < 0.0
    ):
        raise ValueError(
            "loss_fn.invariant_regularizer_weight must be finite and "
            "non-negative."
        )
    if invariant_regularizer == "none" and invariant_regularizer_weight != 0.0:
        raise ValueError(
            "loss_fn.invariant_regularizer_weight must be zero when "
            "invariant_regularizer='none'."
        )
    invariant_min_variance_ratio = float(
        getattr(loss_config, "invariant_min_variance_ratio", 0.0)
    )
    if (
        not math.isfinite(invariant_min_variance_ratio)
        or not 0.0 <= invariant_min_variance_ratio <= 1.0
    ):
        raise ValueError(
            "loss_fn.invariant_min_variance_ratio must lie in [0, 1]."
        )
    invariant_noncollapse_weight = float(
        getattr(loss_config, "invariant_noncollapse_weight", 1.0)
    )
    if (
        not math.isfinite(invariant_noncollapse_weight)
        or invariant_noncollapse_weight < 0.0
    ):
        raise ValueError(
            "loss_fn.invariant_noncollapse_weight must be finite and "
            "non-negative."
        )
    invariant_frequency_weight = float(
        getattr(loss_config, "invariant_frequency_weight", 0.0)
    )
    if (
        not math.isfinite(invariant_frequency_weight)
        or invariant_frequency_weight < 0.0
    ):
        raise ValueError(
            "loss_fn.invariant_frequency_weight must be finite and "
            "non-negative."
        )
    if (
        invariant_regularizer != "action_drift"
        and invariant_frequency_weight != 0.0
    ):
        raise ValueError(
            "loss_fn.invariant_frequency_weight requires "
            "invariant_regularizer='action_drift'."
        )

    try:
        error_metric = _ERROR_METRICS[str(loss_config.error_metric).lower()]
    except KeyError as exc:
        supported = ", ".join(sorted(_ERROR_METRICS))
        raise ValueError(
            f"loss_fn.error_metric must be one of: {supported}."
        ) from exc

    # "gram" measures latent errors in the norm the Koopman map conserves,
    # ||R e||^2 = e* G e with the calibrated G (no gradient through G). With
    # G = C^-1 a direction's error is weighted by its inverse variance, so
    # shrinking a direction no longer lowers its loss.
    latent_error_metric = str(
        getattr(loss_config, "latent_error_metric", "euclidean")
    ).lower()
    if latent_error_metric not in {"euclidean", "gram"}:
        raise ValueError(
            "loss_fn.latent_error_metric must be 'euclidean' or 'gram'."
        )

    rollout_sampling_policy = str(
        getattr(loss_config, "rollout_sampling_policy", "fixed")
    ).lower()
    if rollout_sampling_policy not in {
        "fixed",
        "uniform",
        "stratified",
        "uniform_plus_fixed",
        "stratified_plus_fixed",
    }:
        raise ValueError(
            "loss_fn.rollout_sampling_policy must be one of: fixed, "
            "uniform, stratified, uniform_plus_fixed, "
            "stratified_plus_fixed."
        )
    randomly_sample_rollout = rollout_sampling_policy != "fixed"
    include_fixed_paths = rollout_sampling_policy.endswith("_plus_fixed")
    random_sampling_policy = rollout_sampling_policy.removesuffix(
        "_plus_fixed"
    )
    configured_paths = getattr(loss_config, "rollout_paths", "")
    if include_fixed_paths and not configured_paths:
        raise ValueError(
            f"{rollout_sampling_policy} requires one or more fixed "
            "loss_fn.rollout_paths."
        )
    rollout_paths = (
        parse_rollout_compositions(configured_paths, total_steps=total_steps)
        if configured_paths and (not randomly_sample_rollout or include_fixed_paths)
        else (() if randomly_sample_rollout else _default_rollout_paths(total_steps))
    )
    backprop_steps = int(getattr(loss_config, "backprop_steps", total_steps))
    truncate_rollout_boundaries = bool(
        getattr(loss_config, "truncate_rollout_boundaries", False)
    )
    # Recompute each rollout block in the backward pass (memory only; the loss
    # and its gradients are unchanged).
    remat_rollout_blocks = bool(getattr(loss_config, "remat_rollout_blocks", False))
    rollout_paths_by_key = OrderedDict(
        (str(path), path) for path in rollout_paths
    )
    path_loss_names = OrderedDict()
    if randomly_sample_rollout:
        path_loss_names["random"] = (
            "physical_prediction_loss_random_path",
            "koopman_prediction_loss_random_path",
        )
    path_loss_names.update(
        (
            str(path),
            (
                "physical_prediction_loss_path_"
                f"{rollout_schedule_label(path)}",
                "koopman_prediction_loss_path_"
                f"{rollout_schedule_label(path)}",
            ),
        )
        for path in rollout_paths
    )
    prediction_loss_names = tuple(jax.tree.leaves(path_loss_names))
    required_weight_names = prediction_loss_names
    if include_reconstruction:
        required_weight_names += ("autoencoder_loss",)

    def loss_fn(
        model,
        batch,
        weights,
        ema_model,
        rng=None,
    ):
        u_0, u_traj = batch

        encoded_target = ema_model.encode(u_traj)
        targets = (u_traj, encoded_target)
        motion_metrics = {}
        if motion_horizons:
            indices = jnp.asarray(motion_horizons) - 1
            target_h = encoded_target[:, indices]
            initial = ema_model.encode(u_0)[:, None]
            motion = jax.lax.stop_gradient(_horizon_mse(initial, target_h))
            denominator = jnp.maximum(motion, motion_floor)
            # A physical, encoder-independent reference restores MSE units so the
            # same loss weight is meaningful. This is exactly the mean persistence
            # MSE of a zero-pad or Fourier isometry, independent of latent scale.
            reference = jax.lax.stop_gradient(jnp.maximum(
                jnp.mean(_horizon_mse(u_0[:, None], u_traj[:, indices]))
                * u_0.shape[-1] / target_h.shape[-1], motion_floor,
            ))
            motion_metrics = {"latent_motion_reference_mse": reference,
                              "latent_motion_persistence_mse": motion.mean()}

        def to_metric(latent):
            if latent_error_metric == "euclidean":
                return latent
            factor = jax.lax.stop_gradient(model.koopman.R.matrix)
            return latent @ factor.astype(latent.dtype)

        def prediction_errors(predictions):
            if latent_error_metric == "gram":
                if motion_horizons:
                    raise ValueError(
                        "latent_error_metric='gram' is not combined with "
                        "latent_motion_horizons."
                    )
                return (
                    error_metric(predictions[0], u_traj, axis=None),
                    error_metric(to_metric(predictions[1]), to_metric(encoded_target), axis=None),
                )
            if motion_horizons:
                rel = _horizon_mse(predictions[1][:, indices], target_h) / denominator
                return error_metric(predictions[0], u_traj, axis=None), reference * rel.mean()
            return jax.tree.map(lambda p, y: error_metric(p, y, axis=None), predictions, targets)

        reference_latent = None
        if invariant_regularizer == "inactive_drift":
            encoded_initial = ema_model.encode(u_0)
            if not hasattr(encoded_target, "ndim"):
                raise ValueError(
                    "Inactive drift currently requires the function latent state."
                )
            reference_latent = jax.lax.stop_gradient(
                jnp.concatenate(
                    (encoded_initial[:, None], encoded_target),
                    axis=1,
                )
            )

        action_latent = None
        if invariant_regularizer == "action_drift":
            action_initial = model.encode(u_0)
            action_target = model.encode(u_traj)
            if not hasattr(action_target, "ndim"):
                raise ValueError(
                    "Action drift currently requires the function latent state."
                )
            action_latent = jnp.concatenate(
                (action_initial[:, None], action_target),
                axis=1,
            )

        diversity_latent = None
        if observable_rank_mode != "none":
            # The online encoder and the absence of stop_gradient are
            # intentional: this loss should change the dictionary, not only
            # fit a separate Gram factor to a frozen target.
            diversity_initial = model.encode(u_0)
            diversity_target = model.encode(u_traj)
            if not hasattr(diversity_target, "ndim"):
                raise ValueError(
                    "Observable-rank regularization currently requires the "
                    "function latent state."
                )
            diversity_latent = jnp.concatenate(
                (diversity_initial[:, None], diversity_target),
                axis=1,
            )

        def evaluate_rollout_path(path):
            predictions = model.rollout_with_latent(
                u_0,
                backprop_steps=backprop_steps,
                rollout_schedule=path,
                truncate_rollout_boundaries=truncate_rollout_boundaries,
                **({"remat_blocks": True} if remat_rollout_blocks else {}),
            )
            return prediction_errors(predictions)

        path_losses = OrderedDict()
        if randomly_sample_rollout:
            if rng is None:
                raise ValueError(
                    "Random rollout sampling requires a training RNG."
                )
            cut_after_steps = sample_rollout_cut_mask(
                rng.rollout(),
                total_steps=total_steps,
                policy=random_sampling_policy,
                uninterrupted_probability=float(
                    getattr(
                        loss_config,
                        "rollout_uninterrupted_probability",
                        0.25,
                    )
                ),
                stepwise_probability=float(
                    getattr(
                        loss_config,
                        "rollout_stepwise_probability",
                        0.25,
                    )
                ),
            )
            predictions = model.rollout_with_cut_mask(
                u_0,
                cut_after_steps,
                truncate_rollout_boundaries=truncate_rollout_boundaries,
            )
            path_losses["random"] = prediction_errors(predictions)
        for key, path in rollout_paths_by_key.items():
            path_losses[key] = evaluate_rollout_path(path)
        loss_terms = dict(
            zip(
                prediction_loss_names,
                jax.tree.leaves(path_losses),
                strict=True,
            )
        )

        if include_reconstruction:
            reconstruction = model.autoencode(u_traj)
            loss_terms["autoencoder_loss"] = error_metric(
                reconstruction,
                u_traj,
                axis=None,
            )

        total_loss = jax.tree.reduce(
            jnp.add,
            jax.tree.map(
                jnp.multiply,
                loss_terms,
                weights,
            ),
        )
        regularizer_metrics = motion_metrics
        if lift_reconstruction_weight > 0.0:
            autoencoder = getattr(model, "autoencoder", None)
            if autoencoder is None or not hasattr(
                autoencoder,
                "lift_reconstruction_loss",
            ):
                raise ValueError(
                    "Lifting-only reconstruction requires a Glow "
                    "autoencoder exposing lift_reconstruction_loss()."
                )
            lift_reconstruction_loss = autoencoder.lift_reconstruction_loss(
                u_traj
            )
            total_loss = (
                total_loss
                + lift_reconstruction_weight * lift_reconstruction_loss
            )
            loss_terms["lift_reconstruction_loss"] = lift_reconstruction_loss
        if gram_regularizer != "none":
            (
                gram_loss,
                gram_mean_log_eigenvalue,
                gram_mean_eigenvalue,
            ) = _gram_regularization(
                model,
                gram_regularizer,
                max_condition=gram_condition_max,
            )
            total_loss = total_loss + gram_regularizer_weight * gram_loss
            loss_terms["gram_regularizer_loss"] = gram_loss
            regularizer_metrics.update({
                "gram_mean_log_eigenvalue": gram_mean_log_eigenvalue,
                "gram_mean_eigenvalue": gram_mean_eigenvalue,
            })
            if gram_regularizer == "condition":
                regularizer_metrics["gram_condition_number"] = (
                    _gram_condition_number(model)
                )
        if gram_spectral_normalize and gram_regularizer != "condition":
            # Spectral variants have no Gram loss term, but still expose the
            # effective condition number so the hard bound can be audited.
            regularizer_metrics["gram_condition_number"] = (
                _gram_condition_number(model)
            )
        if latent_cycle_horizons:
            projector_model = (
                ema_model
                if latent_cycle_projector.startswith("ema")
                else model
            )
            latent_cycle_loss = _latent_image_consistency(
                model,
                u_0,
                horizons=latent_cycle_horizons,
                projector_model=projector_model,
                stop_target=(latent_cycle_projector == "ema_stop_target"),
            )
            total_loss = total_loss + latent_cycle_weight * latent_cycle_loss
            loss_terms["latent_cycle_loss"] = latent_cycle_loss
        if observable_rank_mode != "none":
            observable_rank_loss, observable_effective_rank = (
                _observable_rank_regularization(
                    diversity_latent,
                    mode=observable_rank_mode,
                    spatial_dims=int(model.spatial_dims),
                    max_mode=observable_rank_max_mode,
                    centered=observable_rank_centered,
                    target_rank=observable_rank_target,
                    penalty=observable_rank_penalty,
                    logdet_floor=observable_rank_logdet_floor,
                )
            )
            total_loss = (
                total_loss
                + observable_rank_weight * observable_rank_loss
            )
            loss_terms["observable_rank_loss"] = observable_rank_loss
            regularizer_metrics[
                "observable_effective_rank"
            ] = observable_effective_rank
        if invariant_regularizer == "inactive_drift":
            (
                invariant_loss,
                invariant_drift_ratio,
                invariant_noncollapse_loss,
                invariant_within_variance,
                invariant_between_variance,
                invariant_variance_ratio,
            ) = _inactive_drift_regularization(
                model,
                reference_latent,
                min_variance_ratio=invariant_min_variance_ratio,
                noncollapse_weight=invariant_noncollapse_weight,
            )
            total_loss = (
                total_loss
                + invariant_regularizer_weight * invariant_loss
            )
            loss_terms["invariant_regularizer_loss"] = invariant_loss
            regularizer_metrics.update({
                "invariant_drift_ratio": invariant_drift_ratio,
                "invariant_noncollapse_loss": invariant_noncollapse_loss,
                "invariant_within_variance": invariant_within_variance,
                "invariant_between_variance": invariant_between_variance,
                "invariant_variance_ratio": invariant_variance_ratio,
            })
        elif invariant_regularizer == "action_drift":
            (
                invariant_loss,
                action_drift_ratio,
                action_noncollapse_loss,
                action_within_variance,
                action_between_variance,
                action_variance_ratio,
                eig_frequency_drift_ratio,
                eig_frequency_within_variance,
            ) = _action_drift_regularization(
                model,
                action_latent,
                min_variance_ratio=invariant_min_variance_ratio,
                noncollapse_weight=invariant_noncollapse_weight,
                frequency_weight=invariant_frequency_weight,
            )
            total_loss = (
                total_loss
                + invariant_regularizer_weight * invariant_loss
            )
            loss_terms["invariant_regularizer_loss"] = invariant_loss
            regularizer_metrics.update({
                "action_drift_ratio": action_drift_ratio,
                "action_noncollapse_loss": action_noncollapse_loss,
                "action_within_variance": action_within_variance,
                "action_between_variance": action_between_variance,
                "action_variance_ratio": action_variance_ratio,
                "eig_frequency_drift_ratio": eig_frequency_drift_ratio,
                "eig_frequency_within_variance": (
                    eig_frequency_within_variance
                ),
            })
        if stability_regularizer is not None:
            stability_metrics = stability_regularizer(model, u_0, u_traj, rng)
            total_loss = total_loss + stability_metrics["stability_loss"]
            loss_terms["stability_loss"] = stability_metrics.pop("stability_loss")
            regularizer_metrics.update(stability_metrics)
        metrics = loss_terms | regularizer_metrics | {"total_loss": total_loss}

        return total_loss, (loss_terms, metrics)

    metric_names = ["total_loss", *required_weight_names]
    if motion_horizons:
        metric_names.extend(("latent_motion_reference_mse", "latent_motion_persistence_mse"))
    if gram_regularizer != "none":
        metric_names.extend(
            (
                "gram_regularizer_loss",
                "gram_mean_log_eigenvalue",
                "gram_mean_eigenvalue",
            )
        )
        if gram_regularizer == "condition":
            metric_names.append("gram_condition_number")
    if gram_spectral_normalize and gram_regularizer != "condition":
        metric_names.append("gram_condition_number")
    if latent_cycle_horizons:
        metric_names.append("latent_cycle_loss")
    if lift_reconstruction_weight > 0.0:
        metric_names.append("lift_reconstruction_loss")
    if observable_rank_mode != "none":
        metric_names.extend(
            (
                "observable_rank_loss",
                "observable_effective_rank",
            )
        )
    if invariant_regularizer == "inactive_drift":
        metric_names.extend(
            (
                "invariant_regularizer_loss",
                "invariant_drift_ratio",
                "invariant_noncollapse_loss",
                "invariant_within_variance",
                "invariant_between_variance",
                "invariant_variance_ratio",
            )
        )
    elif invariant_regularizer == "action_drift":
        metric_names.extend(
            (
                "invariant_regularizer_loss",
                "action_drift_ratio",
                "action_noncollapse_loss",
                "action_within_variance",
                "action_between_variance",
                "action_variance_ratio",
                "eig_frequency_drift_ratio",
                "eig_frequency_within_variance",
            )
        )

    if stability_regularizer is not None:
        metric_names.extend(STABILITY_METRICS)
    loss_fn.metrics = metric_names  # ty:ignore[unresolved-attribute]
    loss_fn.training_metrics = list(metric_names)  # ty:ignore[unresolved-attribute]
    loss_fn.requires_weights = True  # ty:ignore[unresolved-attribute]
    loss_fn.requires_rng = randomly_sample_rollout or stability_requires_rng  # ty:ignore[unresolved-attribute]
    loss_fn.requires_ema_model = True  # ty:ignore[unresolved-attribute]
    loss_fn.required_weight_names = required_weight_names  # ty:ignore[unresolved-attribute]
    loss_fn.rollout_paths = rollout_paths  # ty:ignore[unresolved-attribute]
    loss_fn.rollout_sampling_policy = rollout_sampling_policy  # ty:ignore[unresolved-attribute]
    return loss_fn


__all__ = ["loss_fn_gukno"]
