"""Corpus calibration for the observable Gram matrix.

The learned observables are spatial means of encoder channels.  This module
estimates their uncentered second moment over a finite trajectory corpus and
turns it into a well-conditioned SPD matrix that can be installed in the
Koopman Cholesky factor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class ObservableGramEstimate:
    """A calibrated Gram matrix and diagnostics for its empirical source."""

    raw_gram: np.ndarray
    gram: np.ndarray
    num_observations: int
    num_trajectories: int
    num_batches: int
    isotropic_loading: float
    raw_min_eigenvalue: float
    raw_max_eigenvalue: float
    raw_condition_number: float
    condition_number: float
    numerical_rank: int
    stable_rank: float
    effective_rank: float
    entropy_rank: float
    lagged_gram_relative_drift: float
    weighting: str
    measure_effective_sample_size: float
    measure_effective_sample_fraction: float
    measure_weight_entropy: float
    measure_weight_min: float
    measure_weight_max: float
    stationarity_loss_initial: float | None = None
    stationarity_loss_final: float | None = None
    pooling: str = "mean"
    # Diagnostics of how close the weighted corpus is to an invariant measure
    # (see ``_invariance_metrics``). Empty for the legacy mean pooling.
    invariance: dict = field(default_factory=dict)

    def metrics(self) -> dict[str, int | float]:
        metrics = {
            "num_observations": self.num_observations,
            "num_trajectories": self.num_trajectories,
            "num_batches": self.num_batches,
            "isotropic_loading": self.isotropic_loading,
            "raw_min_eigenvalue": self.raw_min_eigenvalue,
            "raw_max_eigenvalue": self.raw_max_eigenvalue,
            "raw_condition_number": self.raw_condition_number,
            "condition_number": self.condition_number,
            "numerical_rank": self.numerical_rank,
            "stable_rank": self.stable_rank,
            "effective_rank": self.effective_rank,
            "entropy_rank": self.entropy_rank,
            "lagged_gram_relative_drift": self.lagged_gram_relative_drift,
            "measure_effective_sample_size": self.measure_effective_sample_size,
            "measure_effective_sample_fraction": (
                self.measure_effective_sample_fraction
            ),
            "measure_weight_entropy": self.measure_weight_entropy,
            "measure_weight_min": self.measure_weight_min,
            "measure_weight_max": self.measure_weight_max,
        }
        if self.stationarity_loss_initial is not None:
            metrics["stationarity_loss_initial"] = (
                self.stationarity_loss_initial
            )
        if self.stationarity_loss_final is not None:
            metrics["stationarity_loss_final"] = self.stationarity_loss_final
        metrics.update(self.invariance)
        return metrics


def _spectral_diagnostics(
    eigenvalues: np.ndarray,
) -> tuple[float, float, float, int, float, float, float]:
    eigenvalues = np.asarray(eigenvalues, dtype=np.float64)
    largest = float(eigenvalues[-1])
    smallest = float(eigenvalues[0])
    tolerance = (
        np.finfo(np.float64).eps
        * max(1, eigenvalues.size)
        * max(largest, 1.0)
    )
    numerical_rank = int(np.count_nonzero(eigenvalues > tolerance))
    condition_number = (
        largest / smallest if smallest > tolerance else float("inf")
    )
    nonnegative = np.maximum(eigenvalues, 0.0)
    total = float(nonnegative.sum())
    stable_rank = total / largest if largest > 0.0 else 0.0
    squared_total = float(np.square(nonnegative).sum())
    effective_rank = (
        total**2 / squared_total if squared_total > 0.0 else 0.0
    )
    if total > 0.0:
        probabilities = nonnegative[nonnegative > 0.0] / total
        entropy_rank = float(
            np.exp(-np.sum(probabilities * np.log(probabilities)))
        )
    else:
        entropy_rank = 0.0
    return (
        smallest,
        largest,
        condition_number,
        numerical_rank,
        stable_rank,
        effective_rank,
        entropy_rank,
    )


def isotropically_loaded_gram(
    empirical_gram: np.ndarray,
    *,
    condition_max: float,
) -> tuple[np.ndarray, dict[str, int | float]]:
    """Apply the minimum isotropic loading needed for ``cond(G) <= kappa``.

    The result is trace-normalized to the observable dimension.  This removes
    the scalar gauge freedom in ``R^-1 U R`` and makes identity and empirical
    variants directly comparable without changing the similarity transform.
    """
    empirical = np.asarray(empirical_gram)
    if empirical.ndim != 2 or empirical.shape[0] != empirical.shape[1]:
        raise ValueError("empirical_gram must be a square matrix.")
    if condition_max < 1.0 or not np.isfinite(condition_max):
        raise ValueError("condition_max must be finite and at least one.")
    if not np.all(np.isfinite(empirical)):
        raise ValueError("empirical_gram entries must all be finite.")

    empirical = 0.5 * (empirical + empirical.T.conj())
    raw_eigenvalues = np.linalg.eigvalsh(empirical).real
    (
        raw_minimum,
        raw_maximum,
        raw_condition,
        numerical_rank,
        stable_rank,
        effective_rank,
        entropy_rank,
    ) = _spectral_diagnostics(raw_eigenvalues)
    negative_tolerance = (
        100.0
        * np.finfo(np.float64).eps
        * max(1, empirical.shape[0])
        * max(raw_maximum, 1.0)
    )
    if raw_minimum < -negative_tolerance:
        raise ValueError(
            "Empirical Gram matrix is not positive semidefinite; smallest "
            f"eigenvalue was {raw_minimum:.6g}."
        )
    if raw_maximum <= 0.0:
        raise ValueError("Empirical observables have zero second moment.")

    if condition_max == 1.0:
        loading = float("inf")
        gram = np.eye(empirical.shape[0], dtype=empirical.dtype)
    else:
        loading = max(
            0.0,
            (raw_maximum - condition_max * raw_minimum)
            / (condition_max - 1.0),
        )
        gram = empirical + loading * np.eye(
            empirical.shape[0],
            dtype=empirical.dtype,
        )
        trace = float(np.trace(gram).real)
        if trace <= 0.0:
            raise ValueError("Loaded Gram matrix must have positive trace.")
        gram = gram * (empirical.shape[0] / trace)

    gram = 0.5 * (gram + gram.T.conj())
    installed_eigenvalues = np.linalg.eigvalsh(gram).real
    installed_condition = float(
        installed_eigenvalues[-1] / installed_eigenvalues[0]
    )
    if installed_condition > condition_max * (1.0 + 1e-8):
        raise RuntimeError(
            "Isotropic loading failed to enforce the requested condition "
            f"number: {installed_condition:.6g} > {condition_max:.6g}."
        )
    return gram, {
        "isotropic_loading": loading,
        "raw_min_eigenvalue": raw_minimum,
        "raw_max_eigenvalue": raw_maximum,
        "raw_condition_number": raw_condition,
        "condition_number": installed_condition,
        "numerical_rank": numerical_rank,
        "stable_rank": stable_rank,
        "effective_rank": effective_rank,
        "entropy_rank": entropy_rank,
    }


@nnx.jit
def _observable_means(model: nnx.Module, states: jax.Array) -> jax.Array:
    encoded = model.encode(states)
    return jnp.mean(encoded, axis=model.spatial_axes)


def _batch_states(batch) -> tuple[np.ndarray, int, int]:
    if not isinstance(batch, (tuple, list)) or len(batch) != 2:
        raise ValueError(
            "Gram calibration expects batches of (initial_state, trajectory)."
        )
    initial, trajectory = (np.asarray(value) for value in batch)
    if trajectory.ndim != initial.ndim + 1:
        raise ValueError(
            "Trajectory must have one more (time) axis than initial_state."
        )
    if initial.shape[0] != trajectory.shape[0]:
        raise ValueError("Initial state and trajectory batch sizes must agree.")
    states = np.concatenate((initial[:, None], trajectory), axis=1)
    return (
        states.reshape((-1, *initial.shape[1:])),
        int(initial.shape[0]),
        int(states.shape[1]),
    )


def parse_stationarity_lags(value: str | Iterable[int]) -> tuple[int, ...]:
    """Parse a distinct, increasing collection of positive trajectory lags."""
    if isinstance(value, str):
        lags = tuple(
            int(item.strip())
            for item in value.split(",")
            if item.strip()
        )
    else:
        lags = tuple(int(item) for item in value)
    if not lags or any(lag <= 0 for lag in lags):
        raise ValueError("stationarity_lags must contain positive integers.")
    if tuple(sorted(set(lags))) != lags:
        raise ValueError(
            "stationarity_lags must be distinct and strictly increasing."
        )
    return lags


def _real_observable_features(observables: np.ndarray) -> np.ndarray:
    """Represent complex dictionary evaluations without discarding phase."""
    values = np.asarray(observables)
    if np.iscomplexobj(values):
        values = np.concatenate((values.real, values.imag), axis=-1)
    return np.asarray(values, dtype=np.float32)


def _stationarity_pair_indices(
    num_trajectories: int,
    states_per_trajectory: int,
    lags: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    sources = []
    targets = []
    offsets = np.arange(num_trajectories, dtype=np.int64)[
        :, None
    ] * states_per_trajectory
    for lag in lags:
        if lag >= states_per_trajectory:
            raise ValueError(
                f"Stationarity lag {lag} requires more than "
                f"{states_per_trajectory} states per trajectory."
            )
        times = np.arange(
            states_per_trajectory - lag,
            dtype=np.int64,
        )[None, :]
        source = offsets + times
        sources.append(source.reshape(-1))
        targets.append((source + lag).reshape(-1))
    return np.concatenate(sources), np.concatenate(targets)


def _heldout_stationarity(
    features: np.ndarray,
    weights: np.ndarray,
    *,
    num_trajectories: int,
    states_per_trajectory: int,
    first_holdout: int,
    lags: tuple[int, ...],
    seed: int,
    num_critics: int = 256,
) -> dict[str, float]:
    """Weak-stationarity residual on trajectories the weights were not fit to.

    A fresh random-feature critic (independent of the one used in the fit)
    compares ``E[phi(u_{k+lag})] - E[phi(u_k)]`` with uniform weights and with
    the fitted weights, averaged over the lags. A ratio well below one means
    the weights moved the sample toward an invariant measure; a ratio near or
    above one means they did not.
    """
    if first_holdout >= num_trajectories:
        return {}
    rng = np.random.default_rng(seed)
    projection = rng.normal(
        0.0,
        1.0 / np.sqrt(max(1, features.shape[-1])),
        size=(features.shape[-1], num_critics),
    )
    phase = rng.uniform(0.0, 2.0 * np.pi, size=(num_critics,))
    projected = features.astype(np.float64) @ projection + phase
    critic = np.sqrt(2.0 / num_critics) * np.concatenate(
        (np.cos(projected), np.sin(projected)),
        axis=-1,
    )
    unweighted = []
    weighted = []
    for lag in lags:
        source, target = _stationarity_pair_indices(
            num_trajectories,
            states_per_trajectory,
            (lag,),
        )
        keep = (source // states_per_trajectory) >= first_holdout
        source, target = source[keep], target[keep]
        difference = critic[target] - critic[source]
        pair_weights = weights[source] / weights[source].sum()
        unweighted.append(np.sqrt(np.mean(difference.mean(axis=0) ** 2)))
        weighted.append(
            np.sqrt(np.mean((pair_weights @ difference) ** 2))
        )
    unweighted_mean = float(np.mean(unweighted))
    weighted_mean = float(np.mean(weighted))
    return {
        "heldout_stationarity_unweighted": unweighted_mean,
        "heldout_stationarity_weighted": weighted_mean,
        "heldout_stationarity_ratio": weighted_mean
        / max(unweighted_mean, np.finfo(np.float64).tiny),
    }


def fit_neural_stationary_weights(
    observable_sequences: np.ndarray,
    *,
    lags: tuple[int, ...] = (1, 2, 4, 8),
    hidden_dim: int = 64,
    num_steps: int = 200,
    learning_rate: float = 1e-3,
    batch_size: int = 4096,
    entropy_weight: float = 1e-2,
    ess_min_fraction: float = 0.25,
    ess_weight: float = 1.0,
    logit_clip: float = 5.0,
    critic_features: int = 64,
    seed: int = 1729,
    holdout_fraction: float = 0.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Fit positive neural quadrature weights by weak stationarity.

    The density network consumes stopped dictionary evaluations. Its softmax
    weights define a genuine finite-sample inner product. A fixed random
    feature critic compares the weighted source measure with its pushforward
    at several lags. Entropy and effective-sample-size terms prevent the
    stationary solution from collapsing onto a few states.

    This calibration is deliberately self-contained: the fitted network is a
    quadrature solver, not part of the inference model. Only the resulting
    global Gram matrix is installed and checkpointed.

    With ``holdout_fraction > 0`` the last trajectories are excluded from the
    fit. The weights of their states still come from the network, so the
    stationarity residual measured on them, with an independent random critic,
    shows whether the weights generalize rather than fit the probe.
    """
    import optax

    sequences = np.asarray(observable_sequences)
    if sequences.ndim != 3:
        raise ValueError(
            "observable_sequences must have shape (trajectory, time, channel)."
        )
    if hidden_dim <= 0 or num_steps < 0 or batch_size <= 0:
        raise ValueError(
            "hidden_dim and batch_size must be positive and num_steps non-negative."
        )
    if learning_rate <= 0.0 or not np.isfinite(learning_rate):
        raise ValueError("learning_rate must be positive and finite.")
    if entropy_weight < 0.0 or ess_weight < 0.0:
        raise ValueError("Measure regularizer weights must be non-negative.")
    if not 0.0 < ess_min_fraction <= 1.0:
        raise ValueError("ess_min_fraction must lie in (0, 1].")
    if logit_clip <= 0.0 or critic_features <= 0:
        raise ValueError("logit_clip and critic_features must be positive.")
    if not 0.0 <= holdout_fraction < 1.0:
        raise ValueError("holdout_fraction must lie in [0, 1).")

    lags = parse_stationarity_lags(lags)
    num_trajectories, states_per_trajectory, _ = sequences.shape
    num_holdout = int(round(holdout_fraction * num_trajectories))
    if holdout_fraction > 0.0 and num_trajectories >= 5:
        num_holdout = max(1, num_holdout)
    else:
        num_holdout = 0
    first_holdout = num_trajectories - num_holdout
    flat_observables = sequences.reshape(-1, sequences.shape[-1])
    features = _real_observable_features(flat_observables)
    feature_mean = features.mean(axis=0, dtype=np.float64)
    feature_scale = features.std(axis=0, dtype=np.float64)
    feature_scale = np.maximum(feature_scale, 1e-5)
    features = np.clip(
        (features - feature_mean) / feature_scale,
        -8.0,
        8.0,
    ).astype(np.float32)

    source_indices, target_indices = _stationarity_pair_indices(
        num_trajectories,
        states_per_trajectory,
        lags,
    )
    fit_pairs = (source_indices // states_per_trajectory) < first_holdout
    fit_source_indices = source_indices[fit_pairs]
    fit_target_indices = target_indices[fit_pairs]
    rng = np.random.default_rng(seed)
    projection = rng.normal(
        0.0,
        1.0 / np.sqrt(max(1, features.shape[-1])),
        size=(features.shape[-1], critic_features),
    ).astype(np.float32)
    phase = rng.uniform(
        0.0,
        2.0 * np.pi,
        size=(critic_features,),
    ).astype(np.float32)
    projected = features @ projection + phase
    critic = np.sqrt(2.0 / critic_features) * np.concatenate(
        (np.cos(projected), np.sin(projected)),
        axis=-1,
    )
    critic = np.asarray(critic, dtype=np.float32)

    key_hidden, key_output = jax.random.split(jax.random.key(seed))
    params = {
        "hidden_kernel": jax.random.normal(
            key_hidden,
            (features.shape[-1], hidden_dim),
            dtype=jnp.float32,
        ) / jnp.sqrt(float(max(1, features.shape[-1]))),
        "hidden_bias": jnp.zeros((hidden_dim,), dtype=jnp.float32),
        "output_kernel": 1e-2 * jax.random.normal(
            key_output,
            (hidden_dim,),
            dtype=jnp.float32,
        ) / jnp.sqrt(float(hidden_dim)),
        "output_bias": jnp.zeros((), dtype=jnp.float32),
    }
    optimizer = optax.adam(learning_rate)
    optimizer_state = optimizer.init(params)

    def logits_fn(current_params, batch_features):
        hidden = jnp.tanh(
            batch_features @ current_params["hidden_kernel"]
            + current_params["hidden_bias"]
        )
        raw = hidden @ current_params["output_kernel"] + current_params[
            "output_bias"
        ]
        return logit_clip * jnp.tanh(raw / logit_clip)

    def loss_fn(current_params, source_features, source_critic, target_critic):
        logits = logits_fn(current_params, source_features)
        weights = jax.nn.softmax(logits)
        difference = target_critic - source_critic
        moment_drift = jnp.sum(weights[:, None] * difference, axis=0)
        # Relative to the drift of the uniform sample, so the loss is one at
        # initialization whatever the scale of the states and the lag. The
        # raw drift is tiny for short lags and gave no useful gradient.
        uniform_drift = jax.lax.stop_gradient(jnp.mean(difference, axis=0))
        stationarity = jnp.mean(moment_drift**2) / (
            jnp.mean(uniform_drift**2) + 1e-12
        )
        size = weights.shape[0]
        kl_uniform = jnp.sum(
            weights * jnp.log(jnp.maximum(weights * size, 1e-12))
        )
        ess_fraction = 1.0 / (
            size * jnp.sum(jnp.square(weights))
        )
        ess_penalty = jnp.square(
            jax.nn.relu(ess_min_fraction - ess_fraction)
        )
        total = (
            stationarity
            + entropy_weight * kl_uniform
            + ess_weight * ess_penalty
        )
        return total, (stationarity, kl_uniform, ess_fraction)

    @jax.jit
    def train_step(current_params, current_state, sf, sc, tc):
        (loss, auxiliaries), gradients = jax.value_and_grad(
            loss_fn,
            has_aux=True,
        )(current_params, sf, sc, tc)
        updates, next_state = optimizer.update(
            gradients,
            current_state,
            current_params,
        )
        next_params = optax.apply_updates(current_params, updates)
        return next_params, next_state, loss, auxiliaries

    full_features = jnp.asarray(features)
    full_critic = jnp.asarray(critic)
    diagnostic_size = min(batch_size, fit_source_indices.size)
    diagnostic_selection = np.arange(diagnostic_size, dtype=np.int64)

    def evaluate_loss(current_params, selection):
        source = fit_source_indices[selection]
        target = fit_target_indices[selection]
        return loss_fn(
            current_params,
            full_features[source],
            full_critic[source],
            full_critic[target],
        )

    _, initial_aux = evaluate_loss(params, diagnostic_selection)
    for _ in range(num_steps):
        selection = rng.integers(
            0,
            fit_source_indices.size,
            size=min(batch_size, fit_source_indices.size),
        )
        source = fit_source_indices[selection]
        target = fit_target_indices[selection]
        params, optimizer_state, _, _ = train_step(
            params,
            optimizer_state,
            full_features[source],
            full_critic[source],
            full_critic[target],
        )
    _, final_aux = evaluate_loss(params, diagnostic_selection)

    logits = np.asarray(logits_fn(params, full_features), dtype=np.float64)
    logits -= logits.max()
    weights = np.exp(logits)
    weights /= weights.sum()
    effective_sample_size = float(1.0 / np.square(weights).sum())
    entropy = float(-np.sum(weights * np.log(np.maximum(weights, 1e-300))))
    heldout = _heldout_stationarity(
        features,
        weights,
        num_trajectories=num_trajectories,
        states_per_trajectory=states_per_trajectory,
        first_holdout=first_holdout,
        lags=lags,
        seed=seed + 1,
    )
    return weights, {
        **heldout,
        "effective_sample_size": effective_sample_size,
        "effective_sample_fraction": effective_sample_size / weights.size,
        "weight_entropy": entropy,
        "weight_min": float(weights.min()),
        "weight_max": float(weights.max()),
        "stationarity_loss_initial": float(np.asarray(initial_aux[0])),
        "stationarity_loss_final": float(np.asarray(final_aux[0])),
    }


@nnx.jit
def _pointwise_second_moments(
    model: nnx.Module,
    states: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Return the spatial mean ``g`` and ``mean_x conj(z(x)) z(x)^T`` per state."""
    encoded = model.encode(states)
    channels = encoded.shape[-1]
    flat = encoded.reshape(encoded.shape[0], -1, channels)
    moments = jnp.einsum("bnc,bnd->bcd", jnp.conj(flat), flat) / flat.shape[1]
    return jnp.mean(encoded, axis=model.spatial_axes), moments


def _relative_difference(first: np.ndarray, second: np.ndarray) -> float:
    scale = max(
        0.5 * (np.linalg.norm(first) + np.linalg.norm(second)),
        np.finfo(np.float64).tiny,
    )
    return float(np.linalg.norm(first - second) / scale)


def _whitened_drift(
    source: np.ndarray,
    target: np.ndarray,
    *,
    relative_floor: float = 1e-4,
) -> tuple[float, int]:
    """Root-mean-square relative change of the moment in every direction.

    The source Gram is diagonalized and the change ``target - source`` is
    expressed in its whitened eigenbasis, so each direction counts equally
    however small its variance. Directions below ``relative_floor`` times the
    largest eigenvalue are dropped as numerical noise. Returns the drift and
    the number of directions used; zero means the moments do not change.
    """
    source = 0.5 * (source + source.conj().T)
    eigenvalues, eigenvectors = np.linalg.eigh(source)
    keep = eigenvalues > relative_floor * eigenvalues[-1]
    if not keep.any():
        return float("nan"), 0
    basis = eigenvectors[:, keep] / np.sqrt(eigenvalues[keep])
    change = basis.conj().T @ (target - source) @ basis
    count = int(keep.sum())
    return float(np.linalg.norm(change) / np.sqrt(count)), count


def _moment_weights(weights, lags):
    """Coefficients of each diagnostic as a sum of per-state Gram matrices."""
    length = weights.shape[1]
    early = np.arange(length) < length // 2
    rows = {"gram": weights, "early": weights * early, "late": weights * ~early}
    for lag in lags:
        if lag < length:
            # Targets carry the weight of their source, not their own weight.
            source = weights[:, :-lag]
            rows[lag, "source"] = np.pad(source, ((0, 0), (0, lag)))
            rows[lag, "target"] = np.pad(source, ((0, 0), (lag, 0)))
    return tuple(rows), np.stack([w.ravel() for w in rows.values()])


@jax.jit
def _sum_moments(coefficients, moments):
    return jnp.einsum("ks,scd->kcd", coefficients, moments)


def _pointwise_pass(
    model: nnx.Module,
    dataset: Iterable,
    *,
    weights: np.ndarray | None,
    lags: tuple[int, ...],
    encode_batch_size: int,
    max_batches: int,
) -> dict:
    """One pass over the corpus accumulating weighted pointwise moments.

    ``weights`` has one entry per state in iteration order (trajectory-major).
    ``None`` means uniform weights. Besides the total moment, it accumulates
    the moments of the sources and the lag-pushed targets (weighted by the
    source weights, which is the pushforward of the weighted measure) and of
    the first and second halves of every trajectory.
    """
    encode_chunk = nnx.cached_partial(_pointwise_second_moments, model)
    iterator = iter(dataset)
    num_trajectories = 0
    states_per_trajectory = None
    num_batches = 0
    sums = None
    masses = None
    means = []
    try:
        for batch_index, batch in enumerate(iterator):
            if max_batches and batch_index >= max_batches:
                break
            states, count, length = _batch_states(batch)
            if states_per_trajectory is None:
                states_per_trajectory = length
            elif states_per_trajectory != length:
                raise ValueError(
                    "All calibration trajectories must have the same length."
                )
            if weights is None:
                state_weights = np.ones((count, length))
            else:
                first = num_trajectories * length
                state_weights = np.asarray(
                    weights[first : first + count * length], dtype=np.float64
                ).reshape(count, length)
            keys, coefficients = _moment_weights(state_weights, lags)
            batch_masses = coefficients.sum(axis=1)
            masses = batch_masses if masses is None else masses + batch_masses

            chunk_means = []
            batch_sums = None
            for start in range(0, states.shape[0], encode_batch_size):
                chunk = slice(start, start + encode_batch_size)
                mean, moments = encode_chunk(jnp.asarray(states[chunk]))
                dtype = np.complex128 if jnp.iscomplexobj(mean) else np.float64
                chunk_means.append(np.asarray(mean, dtype=dtype))
                # Keep the encoder in its native precision. Accumulate the
                # diagnostics in double as before, transferring only summaries
                # rather than one channels-by-channels matrix per corpus state.
                with jax.enable_x64():
                    partial = _sum_moments(jnp.asarray(coefficients[:, chunk]), moments)
                    batch_sums = partial if batch_sums is None else batch_sums + partial
            batch_sums = np.asarray(batch_sums)
            sums = batch_sums if sums is None else sums + batch_sums
            means.append(np.concatenate(chunk_means).reshape(count, length, -1))
            num_trajectories += count
            num_batches += 1
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            close()
    if sums is None:
        raise ValueError("Gram calibration dataset produced no observations.")
    averages = {
        key: value / mass if mass > 0 else None
        for key, value, mass in zip(keys, sums, masses, strict=True)
    }
    means = np.concatenate(means, axis=0)
    if not (np.isfinite(means).all() and np.isfinite(averages["gram"]).all()):
        # A diverged encoder, not a nondeterministic dataset. The sweep runners
        # recognize "NaN detected" as a divergence (a result, not a crash).
        raise RuntimeError(
            "NaN detected in Gram calibration: the encoded calibration states "
            "are not finite (the model has diverged)."
        )
    return {
        "gram": averages["gram"],
        "halves": [averages["early"], averages["late"]],
        "lags": {
            lag: (averages[lag, "source"], averages[lag, "target"])
            for lag in lags if (lag, "source") in averages
        },
        "means": means,
        "num_trajectories": num_trajectories,
        "states_per_trajectory": states_per_trajectory,
        "num_batches": num_batches,
    }


def _invariance_metrics(
    uniform: dict,
    weighted: dict,
    fit_diagnostics: dict,
) -> dict[str, float]:
    """Diagnostics of how close the weighted corpus is to an invariant measure.

    An invariant measure has equal second moments before and after the flow
    and in every time window. Each metric is a relative Frobenius difference,
    so zero means the Gram does not change. The uniform values describe the raw
    corpus; the weighted values describe the measure that defines ``G``. The
    held-out stationarity ratio is separate: it is computed on trajectories the
    weights were not fit to, with a critic the fit never saw.
    """
    metrics: dict[str, float] = {}
    for name, result in (("uniform", uniform), ("weighted", weighted)):
        drifts = []
        whitened_drifts = []
        for lag, (source, target) in sorted(result["lags"].items()):
            drift = _relative_difference(source, target)
            metrics[f"lag{lag}_gram_drift_{name}"] = drift
            drifts.append(drift)
            whitened, count = _whitened_drift(source, target)
            metrics[f"lag{lag}_whitened_drift_{name}"] = whitened
            whitened_drifts.append(whitened)
            metrics[f"num_whitened_directions_{name}"] = count
        if drifts:
            metrics[f"lag_gram_drift_{name}_mean"] = float(np.mean(drifts))
            metrics[f"lag_whitened_drift_{name}_mean"] = float(
                np.mean(whitened_drifts)
            )
        early, late = result["halves"]
        if early is not None and late is not None:
            metrics[f"time_halves_gram_drift_{name}"] = _relative_difference(
                early, late
            )
            metrics[f"time_halves_whitened_drift_{name}"] = _whitened_drift(
                early, late
            )[0]
    metrics["weighted_vs_uniform_gram_difference"] = _relative_difference(
        weighted["gram"], uniform["gram"]
    )
    for key in (
        "heldout_stationarity_unweighted",
        "heldout_stationarity_weighted",
        "heldout_stationarity_ratio",
    ):
        if key in fit_diagnostics:
            metrics[key] = float(fit_diagnostics[key])
    return metrics


def _clip_rounding_negatives(
    gram: np.ndarray,
    *,
    relative_tolerance: float = 1e-5,
) -> np.ndarray:
    """Zero eigenvalues that are negative only through float32 rounding.

    The moments are formed in float32, and the zero-padded latent channels make
    the Gram exactly rank deficient, so its smallest eigenvalues come out as
    tiny negative numbers. Anything below ``-relative_tolerance * max`` is a
    real error and is left for ``isotropically_loaded_gram`` to reject.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    largest = float(eigenvalues[-1])
    if eigenvalues[0] >= 0.0 or eigenvalues[0] < -relative_tolerance * max(
        largest, 0.0
    ):
        return gram
    clipped = np.maximum(eigenvalues, 0.0)
    result = (eigenvectors * clipped) @ eigenvectors.conj().T
    return 0.5 * (result + result.conj().T)


def _estimate_pointwise(
    model: nnx.Module,
    dataset: Iterable,
    *,
    condition_max: float,
    max_batches: int,
    encode_batch_size: int,
    weighting: str,
    stationarity_lags: tuple[int, ...],
    holdout_fraction: float,
    measure_kwargs: dict,
) -> ObservableGramEstimate:
    """Calibrate ``G = E_mu[ mean_x z(x)^* z(x) ]`` for a pointwise operator.

    The Koopman matrix acts on ``z(x)`` at every ``x``, so the conserved
    quantity is ``z(x)^* G z(x)``. The matching Gram averages the pointwise
    outer products over the domain first and over states second, which is not
    the second moment of the spatial mean.
    """
    calibration_model = nnx.clone(model)
    calibration_model.eval()
    passes = dict(
        lags=stationarity_lags,
        encode_batch_size=encode_batch_size,
        max_batches=max_batches,
    )
    uniform = _pointwise_pass(
        calibration_model, dataset, weights=None, **passes
    )
    num_trajectories = uniform["num_trajectories"]
    states_per_trajectory = uniform["states_per_trajectory"]
    num_observations = num_trajectories * states_per_trajectory
    fit_diagnostics: dict = {}
    if weighting == "uniform":
        weighted = uniform
        weights = None
    else:
        sequences = uniform["means"]
        weights, fit_diagnostics = fit_neural_stationary_weights(
            sequences,
            lags=stationarity_lags,
            holdout_fraction=holdout_fraction,
            **measure_kwargs,
        )
        weighted = _pointwise_pass(
            calibration_model, dataset, weights=weights.reshape(-1), **passes
        )
        scale = max(float(np.abs(sequences).max()), 1e-12)
        if weighted["means"].shape != sequences.shape or not np.allclose(
            weighted["means"], sequences, rtol=1e-3, atol=1e-4 * scale
        ):
            raise ValueError(
                "The calibration dataset did not return the same states on "
                "its second pass; weighted calibration needs a deterministic "
                "finite dataset."
            )

    raw_gram = weighted["gram"]
    raw_gram = _clip_rounding_negatives(0.5 * (raw_gram + raw_gram.T.conj()))
    gram, diagnostics = isotropically_loaded_gram(
        raw_gram,
        condition_max=condition_max,
    )
    invariance = _invariance_metrics(uniform, weighted, fit_diagnostics)
    lag_one = weighted["lags"].get(1)
    lagged_drift = (
        _relative_difference(*lag_one) if lag_one is not None else float("nan")
    )
    if weights is None:
        sample_size = float(num_observations)
        sample_fraction = 1.0
        entropy = float(np.log(num_observations))
        weight_min = weight_max = 1.0 / num_observations
    else:
        sample_size = fit_diagnostics["effective_sample_size"]
        sample_fraction = fit_diagnostics["effective_sample_fraction"]
        entropy = fit_diagnostics["weight_entropy"]
        weight_min = fit_diagnostics["weight_min"]
        weight_max = fit_diagnostics["weight_max"]
    return ObservableGramEstimate(
        raw_gram=raw_gram,
        gram=gram,
        num_observations=num_observations,
        num_trajectories=num_trajectories,
        num_batches=uniform["num_batches"],
        lagged_gram_relative_drift=lagged_drift,
        weighting=weighting,
        measure_effective_sample_size=sample_size,
        measure_effective_sample_fraction=sample_fraction,
        measure_weight_entropy=entropy,
        measure_weight_min=weight_min,
        measure_weight_max=weight_max,
        stationarity_loss_initial=fit_diagnostics.get(
            "stationarity_loss_initial"
        ),
        stationarity_loss_final=fit_diagnostics.get("stationarity_loss_final"),
        pooling="pointwise",
        invariance=invariance,
        **diagnostics,
    )


def estimate_observable_gram(
    model: nnx.Module,
    dataset: Iterable,
    *,
    condition_max: float,
    max_batches: int = 0,
    encode_batch_size: int = 64,
    weighting: str = "uniform",
    stationarity_lags: tuple[int, ...] = (1, 2, 4, 8),
    measure_hidden_dim: int = 64,
    measure_num_steps: int = 200,
    measure_learning_rate: float = 1e-3,
    measure_batch_size: int = 4096,
    measure_entropy_weight: float = 1e-2,
    measure_ess_min_fraction: float = 0.25,
    measure_ess_weight: float = 1.0,
    measure_logit_clip: float = 5.0,
    measure_critic_features: int = 64,
    measure_seed: int = 1729,
    pooling: str = "mean",
    holdout_fraction: float = 0.0,
) -> ObservableGramEstimate:
    """Stream a finite corpus and estimate ``E_mu[g(u)^* g(u)]`` on host.

    ``pooling='mean'`` (the original estimator) uses the spatial mean ``g`` of
    the encoder channels. ``pooling='pointwise'`` instead averages the outer
    products ``z(x)^* z(x)`` over the domain before averaging over states,
    which is the Gram that matches a pointwise Koopman operator; it also
    reports the invariance diagnostics of ``_invariance_metrics``.

    ``weighting='uniform'`` estimates the ordinary finite occupation measure.
    ``weighting='neural_stationary'`` fits a positive dictionary-conditioned
    density by multi-lag weak stationarity before forming the same uncentered
    moment. Only spatially pooled observables cross the device boundary.
    """
    if max_batches < 0:
        raise ValueError("max_batches must be non-negative (zero means all).")
    if encode_batch_size <= 0:
        raise ValueError("encode_batch_size must be positive.")
    weighting = str(weighting).lower()
    if weighting not in {"uniform", "neural_stationary"}:
        raise ValueError(
            "weighting must be 'uniform' or 'neural_stationary'."
        )
    stationarity_lags = parse_stationarity_lags(stationarity_lags)
    pooling = str(pooling).lower()
    if pooling not in {"mean", "pointwise"}:
        raise ValueError("pooling must be 'mean' or 'pointwise'.")
    if pooling == "pointwise":
        return _estimate_pointwise(
            model,
            dataset,
            condition_max=condition_max,
            max_batches=max_batches,
            encode_batch_size=encode_batch_size,
            weighting=weighting,
            stationarity_lags=stationarity_lags,
            holdout_fraction=holdout_fraction,
            measure_kwargs=dict(
                hidden_dim=measure_hidden_dim,
                num_steps=measure_num_steps,
                learning_rate=measure_learning_rate,
                batch_size=measure_batch_size,
                entropy_weight=measure_entropy_weight,
                ess_min_fraction=measure_ess_min_fraction,
                ess_weight=measure_ess_weight,
                logit_clip=measure_logit_clip,
                critic_features=measure_critic_features,
                seed=measure_seed,
            ),
        )

    calibration_model = nnx.clone(model)
    calibration_model.eval()
    iterator = iter(dataset)
    outer_sum = None
    num_observations = 0
    num_trajectories = 0
    num_batches = 0
    lag_source_outer_sum = None
    lag_target_outer_sum = None
    num_lag_pairs = 0
    observable_sequences = [] if weighting == "neural_stationary" else None
    try:
        for batch_index, batch in enumerate(iterator):
            if max_batches and batch_index >= max_batches:
                break
            states, trajectories, states_per_trajectory = _batch_states(batch)
            num_trajectories += trajectories
            num_batches += 1
            batch_observable_chunks = []
            for start in range(0, states.shape[0], encode_batch_size):
                state_chunk = jnp.asarray(
                    states[start : start + encode_batch_size]
                )
                observables = np.asarray(
                    _observable_means(calibration_model, state_chunk)
                )
                if observables.ndim != 2:
                    raise ValueError(
                        "Spatially averaged observables must have shape "
                        "(batch, channels)."
                    )
                accumulator_dtype = (
                    np.complex128
                    if np.iscomplexobj(observables)
                    else np.float64
                )
                observables = observables.astype(
                    accumulator_dtype,
                    copy=False,
                )
                batch_observable_chunks.append(observables)
                if outer_sum is None:
                    outer_sum = np.zeros(
                        (observables.shape[-1], observables.shape[-1]),
                        dtype=accumulator_dtype,
                    )
                elif outer_sum.shape[-1] != observables.shape[-1]:
                    raise ValueError(
                        "Observable width changed within the calibration corpus."
                    )
                outer_sum += observables.conj().T @ observables
                num_observations += int(observables.shape[0])

            # Invariance would imply equal one-step source and target
            # marginals. Their Gram discrepancy is only a second-moment
            # diagnostic, not a proof that the sampled occupation measure is
            # invariant.
            observable_sequence = np.concatenate(
                batch_observable_chunks,
                axis=0,
            ).reshape(trajectories, states_per_trajectory, -1)
            if observable_sequences is not None:
                observable_sequences.append(observable_sequence)
            lag_source = observable_sequence[:, :-1].reshape(
                -1,
                observable_sequence.shape[-1],
            )
            lag_target = observable_sequence[:, 1:].reshape(
                -1,
                observable_sequence.shape[-1],
            )
            if lag_source_outer_sum is None:
                lag_source_outer_sum = np.zeros_like(outer_sum)
                lag_target_outer_sum = np.zeros_like(outer_sum)
            lag_source_outer_sum += lag_source.conj().T @ lag_source
            lag_target_outer_sum += lag_target.conj().T @ lag_target
            num_lag_pairs += int(lag_source.shape[0])
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            close()

    if outer_sum is None or num_observations == 0:
        raise ValueError("Gram calibration dataset produced no observations.")
    if (
        lag_source_outer_sum is None
        or lag_target_outer_sum is None
        or num_lag_pairs == 0
    ):
        raise ValueError(
            "Gram calibration trajectories must contain at least two states."
        )
    stationarity_loss_initial = None
    stationarity_loss_final = None
    if observable_sequences is None:
        raw_gram = outer_sum / num_observations
        measure_effective_sample_size = float(num_observations)
        measure_effective_sample_fraction = 1.0
        measure_weight_entropy = float(np.log(num_observations))
        measure_weight_min = 1.0 / num_observations
        measure_weight_max = measure_weight_min
        lag_source_gram = lag_source_outer_sum / num_lag_pairs
        lag_target_gram = lag_target_outer_sum / num_lag_pairs
    else:
        sequences = np.concatenate(observable_sequences, axis=0)
        weights, measure_diagnostics = fit_neural_stationary_weights(
            sequences,
            lags=stationarity_lags,
            hidden_dim=measure_hidden_dim,
            num_steps=measure_num_steps,
            learning_rate=measure_learning_rate,
            batch_size=measure_batch_size,
            entropy_weight=measure_entropy_weight,
            ess_min_fraction=measure_ess_min_fraction,
            ess_weight=measure_ess_weight,
            logit_clip=measure_logit_clip,
            critic_features=measure_critic_features,
            seed=measure_seed,
        )
        flat_observables = sequences.reshape(-1, sequences.shape[-1])
        raw_gram = flat_observables.conj().T @ (
            weights[:, None] * flat_observables
        )
        source_indices, target_indices = _stationarity_pair_indices(
            sequences.shape[0],
            sequences.shape[1],
            (1,),
        )
        pair_weights = weights[source_indices]
        pair_weights /= pair_weights.sum()
        lag_source = flat_observables[source_indices]
        lag_target = flat_observables[target_indices]
        lag_source_gram = lag_source.conj().T @ (
            pair_weights[:, None] * lag_source
        )
        lag_target_gram = lag_target.conj().T @ (
            pair_weights[:, None] * lag_target
        )
        measure_effective_sample_size = measure_diagnostics[
            "effective_sample_size"
        ]
        measure_effective_sample_fraction = measure_diagnostics[
            "effective_sample_fraction"
        ]
        measure_weight_entropy = measure_diagnostics["weight_entropy"]
        measure_weight_min = measure_diagnostics["weight_min"]
        measure_weight_max = measure_diagnostics["weight_max"]
        stationarity_loss_initial = measure_diagnostics[
            "stationarity_loss_initial"
        ]
        stationarity_loss_final = measure_diagnostics[
            "stationarity_loss_final"
        ]

    raw_gram = 0.5 * (raw_gram + raw_gram.T.conj())
    lagged_scale = max(
        0.5
        * (
            np.linalg.norm(lag_source_gram)
            + np.linalg.norm(lag_target_gram)
        ),
        np.finfo(np.float64).tiny,
    )
    lagged_gram_relative_drift = float(
        np.linalg.norm(lag_target_gram - lag_source_gram) / lagged_scale
    )
    gram, diagnostics = isotropically_loaded_gram(
        raw_gram,
        condition_max=condition_max,
    )
    return ObservableGramEstimate(
        raw_gram=raw_gram,
        gram=gram,
        num_observations=num_observations,
        num_trajectories=num_trajectories,
        num_batches=num_batches,
        lagged_gram_relative_drift=lagged_gram_relative_drift,
        weighting=weighting,
        measure_effective_sample_size=measure_effective_sample_size,
        measure_effective_sample_fraction=measure_effective_sample_fraction,
        measure_weight_entropy=measure_weight_entropy,
        measure_weight_min=measure_weight_min,
        measure_weight_max=measure_weight_max,
        stationarity_loss_initial=stationarity_loss_initial,
        stationarity_loss_final=stationarity_loss_final,
        **diagnostics,
    )


def inverse_covariance_metric(second_moment: np.ndarray) -> np.ndarray:
    """The metric the operator preserves, built from the calibrated second moment.

    ``second_moment`` is ``E[conj(z) z^T]``. The operator maps latent *values*,
    ``z -> T z``, with ``T^* G T = G``. A map that preserves the distribution of
    ``z`` keeps ``C = E[z z^*] = conj(second_moment)`` fixed, ``T C T^* = C``,
    which is ``T^* C^{-1} T = C^{-1}``. So ``G = C^{-1}``, trace-normalized; it
    keeps the condition number of ``second_moment``. (``second_moment`` itself is
    the Gram of observable *coefficients*, which evolve by ``T^T``.)
    """
    covariance = np.asarray(second_moment).conj()
    covariance = covariance.astype(np.result_type(covariance.dtype, np.float64))
    inverse = np.linalg.inv(covariance)
    inverse = 0.5 * (inverse + inverse.T.conj())
    return inverse * (inverse.shape[0] / float(np.trace(inverse).real))


def install_observable_gram(model: nnx.Module, gram: np.ndarray) -> None:
    """Install the operator metric for a calibrated second moment.

    ``gram`` is the calibrated ``E[conj(z) z^T]``; the model receives
    :func:`inverse_covariance_metric` of it.
    """
    koopman = getattr(model, "koopman", None)
    factor = getattr(koopman, "R", None)
    setter = getattr(factor, "set_gram_matrix", None)
    if setter is None:
        raise ValueError(
            "Corpus Gram calibration requires a Cholesky Koopman Gram factor."
        )
    if getattr(factor, "trainable", True):
        raise ValueError(
            "Corpus-calibrated Gram factors must set arch.gram_trainable=false."
        )
    setter(inverse_covariance_metric(gram))


def should_calibrate_gram(
    step: int,
    *,
    warmup_steps: int,
    every_steps: int,
) -> bool:
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be non-negative.")
    if every_steps <= 0:
        raise ValueError("every_steps must be positive.")
    return step >= warmup_steps and (step - warmup_steps) % every_steps == 0
