"""Closure under latent orbits and phase-averaged empirical distributions.

No physical Hamiltonian, mass, momentum, or PDE derivative is used here.
All invariants refer to the model's complex modal phase action.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp


METRIC_NAMES = (
    "stability_loss",
    "stability_closure",
    "stability_boundary_invariants",
    "stability_energy_growth",
    "stability_true_invariants",
    "stability_action_variance",
    "stability_latent_energy_drift",
    "stability_basis_defect",
)


def phase_randomized_latent(koopman, latent, key):
    """Sample one phase per trajectory/channel, shared over all spatial axes.

    With an orthonormal Q and invariant-conditioned frequencies, Haar
    averaging these rotations gives a stationary latent distribution. It
    does not establish stationarity of decoded physical states.
    """
    whitened = koopman.R.encode(latent)
    modal = koopman.S.Q.decode(whitened)
    if not jnp.iscomplexobj(modal):
        raise ValueError("Phase sampling requires complex unitary modal coordinates.")
    shape = (latent.shape[0],) + (1,) * (latent.ndim - 2) + (modal.shape[-1],)
    angles = jax.random.uniform(key, shape, minval=-jnp.pi, maxval=jnp.pi)
    change = modal * (jnp.exp(1j * angles) - 1.0)
    return latent + koopman.R.decode(koopman.S.Q.encode(change))


def _energy(x):
    return jnp.mean(jnp.abs(x) ** 2, axis=tuple(range(1, x.ndim)))


def _invariants(whitened, basis):
    modal = whitened @ basis.conj()
    inactive = whitened - modal @ basis.T
    spatial_axes = tuple(range(1, modal.ndim - 1))
    actions = jnp.mean(jnp.abs(modal) ** 2, axis=spatial_axes)
    return actions, inactive


def _invariant_discrepancy(reference, candidate, basis):
    actions, inactive = _invariants(reference, basis)
    next_actions, next_inactive = _invariants(candidate, basis)
    # Normalize by total sample energy, not small individual action values.
    scale = jax.lax.stop_gradient(jnp.maximum(_energy(reference), 1e-12))
    return jnp.mean(
        jnp.mean((next_actions - actions) ** 2, axis=-1) / scale**2
        + _energy(next_inactive - inactive) / scale
    )


def make_stability_regularizer(config):
    """Return an optional regularizer and whether it needs random phases."""
    mode = str(getattr(config, "stability_sampling", "none"))
    if mode not in {"none", "orbit", "orbit_phase"}:
        raise ValueError("stability_sampling must be none, orbit, or orbit_phase.")
    weights = tuple(float(getattr(config, name, 0.0)) for name in (
        "stability_closure_weight", "stability_invariant_weight",
        "stability_growth_weight", "stability_true_invariant_weight",
    ))
    if any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError("Stability weights must be finite and non-negative.")
    if (mode == "none") != (not any(weights)):
        raise ValueError("Active stability sampling and positive weights must be set together.")
    if mode == "none":
        return None, False
    horizons = tuple(int(v) for v in str(
        getattr(config, "stability_horizons", "8,32,128")
    ).split(",") if v.strip())
    if not horizons or min(horizons) <= 0 or len(set(horizons)) != len(horizons):
        raise ValueError("stability_horizons must contain distinct positive steps.")
    max_samples = int(getattr(config, "stability_max_samples", 4))
    if max_samples <= 0:
        raise ValueError("stability_max_samples must be positive.")

    def regularizer(model, u0, trajectory, rng):
        koopman = model.koopman
        if getattr(koopman, "eigval_context_mode", None) not in {
            "invariants", "action_invariants"
        }:
            raise ValueError("Stability sampling requires invariant spectral context.")
        if model.dt is None or not math.isfinite(float(model.dt)) or model.dt <= 0:
            raise ValueError("Stability sampling requires a positive model.dt.")
        initial = u0[:max_samples]
        encoded = model.encode(initial)
        # Freeze the metric/basis for comparison, so the correction is trained
        # in the current geometry. The supervised losses still train R and Q.
        factor = jax.lax.stop_gradient(koopman.R.matrix)
        basis = jax.lax.stop_gradient(koopman.S.Q.matrix)
        samples = [model.evolve_latent(encoded, h * model.dt)[:, 0] for h in horizons]
        if mode == "orbit_phase":
            if rng is None:
                raise ValueError("Phase sampling requires a training RNG.")
            samples.append(phase_randomized_latent(koopman, encoded, rng.stability()))
        resolution = initial.shape[-int(model.spatial_dims) - 1:-1]
        closure, invariant, growth = [], [], []
        for sample in samples:
            # Treat sampled orbits as targets; differentiate through both
            # online D and E in their round trip, not through target generation.
            sample = jax.lax.stop_gradient(sample)
            projected = model.encode(model.decode(sample, resolution=resolution))
            reference = sample @ factor
            candidate = projected @ factor
            scale = jax.lax.stop_gradient(jnp.maximum(_energy(reference), 1e-12))
            closure.append(jnp.mean(_energy(candidate - reference) / scale))
            invariant.append(_invariant_discrepancy(reference, candidate, basis))
            growth.append(jnp.mean(jax.nn.relu(_energy(candidate) / scale - 1)**2))
        zero = jnp.zeros((), dtype=encoded.real.dtype)
        true_invariants = zero
        if weights[3] > 0:
            reference = jax.lax.stop_gradient(encoded @ factor)
            endpoint = model.encode(trajectory[:max_samples, -1]) @ factor
            true_invariants = _invariant_discrepancy(reference, endpoint, basis)
        actions, _ = _invariants(encoded @ factor, basis)
        action_variance = jnp.mean(jnp.var(actions, axis=0))
        initial_energy = jnp.maximum(_energy(encoded @ factor), 1e-12)
        latent_drift = jnp.mean(jnp.stack([
            jnp.mean(jnp.abs(_energy(sample @ factor) / initial_energy - 1))
            for sample in samples
        ]))
        basis_defect = jnp.mean(jnp.abs(
            basis.conj().T @ basis - jnp.eye(basis.shape[-1], dtype=basis.dtype)
        )**2)
        values = (jnp.mean(jnp.stack(closure)), jnp.mean(jnp.stack(invariant)),
                  jnp.mean(jnp.stack(growth)), true_invariants)
        total = sum(w * value for w, value in zip(weights, values))
        return dict(zip(METRIC_NAMES, (
            total, *values, action_variance, latent_drift, basis_defect,
        ), strict=True))

    return regularizer, mode == "orbit_phase"
