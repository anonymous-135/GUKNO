from __future__ import annotations

from functools import partial

import interpax
from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np


# Fraction of ``dt_koop`` within which a time counts as lying on a boundary.
BOUNDARY_TOLERANCE = 1e-4


def _resolution_from_state(model, u):
    return u.shape[-model.spatial_dims - 1 : -1]


def _decode_evolved(model, u_0, t):
    encoded = model.encode(u_0)
    evolved = model.evolve_latent(encoded, t)
    return model.decode(evolved, resolution=_resolution_from_state(model, u_0))


def _discrete_rollout_plan(model, *, steps, dt_koop, rollout_type):
    """Plan fixed-step evolution without treating query spacing as model time."""
    if rollout_type == "no_rollout":
        return steps, 1

    dt_koop = model.dt_koop if dt_koop is None else float(dt_koop)
    if not np.isfinite(dt_koop):
        return steps, 1
    if dt_koop <= 0.0:
        raise ValueError("dt_koop must be positive for discrete rollout.")

    # A discrete Koopman matrix represents one complete training-time step.
    # It has no defined fractional power, so requests for finer re-encoding
    # boundaries use the smallest representable block: one model step.
    ratio = dt_koop / float(model.dt)
    if ratio <= 1.0:
        koopman_steps = 1
    else:
        koopman_steps = int(round(ratio))
        if abs(ratio - koopman_steps) > 1e-5:
            raise ValueError(
                "dt_koop must be an integer multiple of model.dt for a "
                "discrete Koopman operator."
            )
    return koopman_steps, (steps + koopman_steps - 1) // koopman_steps


def discrete_interpolated(
    model,
    u_0,
    t,
    *,
    dt_koop=None,
    rollout_type=None,
    interpolation_method="linear",
):
    """Evaluate a fixed-step Koopman model and interpolate only its outputs.

    The learned matrix advances by ``model.dt`` regardless of the requested
    output grid.  This prevents a doubled-resolution evaluation from applying
    the matrix twice as often over the same physical horizon.
    """
    t = jnp.asarray(t)
    if t.ndim != 1 or t.shape[0] == 0:
        raise ValueError("Discrete inference requires a non-empty rank-one time grid.")
    t_host = np.asarray(t)
    if not np.all(np.isfinite(t_host)) or np.any(t_host < 0.0):
        raise ValueError("Discrete inference times must be non-negative and finite.")
    if not np.all(np.diff(t_host) > 0.0):
        raise ValueError("Discrete inference times must be strictly increasing.")

    steps = max(1, int(np.ceil(t_host[-1] / float(model.dt))))
    return _discrete_interpolated_from_plan(
        model,
        u_0,
        t,
        steps=steps,
        dt_koop=dt_koop,
        rollout_type=rollout_type,
        interpolation_method=interpolation_method,
    )


def _discrete_interpolated_from_plan(
    model,
    u_0,
    t,
    *,
    steps,
    dt_koop,
    rollout_type,
    interpolation_method,
):
    t_knots = jnp.arange(0, steps + 1, dtype=t.dtype) * model.dt
    rollout_type = model.rollout_type if rollout_type is None else rollout_type
    koopman_steps, repeat_steps = _discrete_rollout_plan(
        model,
        steps=steps,
        dt_koop=dt_koop,
        rollout_type=rollout_type,
    )

    u_pred = model(
        u_0,
        koopman_steps=koopman_steps,
        repeat_steps=repeat_steps,
        backprop_steps=None,
        sow=False,
        dt=model.dt,
        rollout_type=rollout_type,
    )
    u_knots = jnp.concatenate([u_0[:, None], u_pred[:, :steps]], axis=1)

    u_pred_interpolated = interpax.interp1d(
        t,
        t_knots,
        jnp.moveaxis(u_knots, 1, 0),
        method=interpolation_method,
    )
    return jnp.moveaxis(u_pred_interpolated, 0, 1)


def discrete_equidistant_interpolated(
    model,
    u_0,
    *,
    num_steps,
    dt,
    dt_koop=None,
    rollout_type=None,
    interpolation_method="linear",
):
    """Scalar-plan counterpart of :func:`discrete_interpolated`.

    Evaluators already know the regular-grid extent, so this variant avoids a
    device-to-host conversion of a constructed time array.
    """
    horizon = num_steps * dt
    model_steps = max(1, int(np.ceil(horizon / float(model.dt))))
    t = jnp.arange(1, num_steps + 1, dtype=jnp.float32) * dt
    return _discrete_interpolated_from_plan(
        model,
        u_0,
        t,
        steps=model_steps,
        dt_koop=dt_koop,
        rollout_type=rollout_type,
        interpolation_method=interpolation_method,
    )


@nnx.jit
def continuous_direct(model, u_0, t):
    return _decode_evolved(model, u_0, t)


def evenly_spaced_rollout(
    model,
    u_0,
    t,
    *,
    dt_koop,
    rollout_type,
    t_host=None,
):
    if t.ndim != 1 or t.shape[0] == 0:
        return None

    # Inference planning is Python-side already.  Transfer the small time grid
    # once rather than issuing several scalar device synchronizations.
    t_host = np.asarray(t) if t_host is None else t_host
    dts = np.diff(np.concatenate([np.asarray([0.0], dtype=t_host.dtype), t_host]))
    if not np.isfinite(dt_koop) or not np.allclose(dts, dts[0]):
        return None

    dt = float(dts[0])
    if dt <= 0.0:
        return None

    ratio = float(dt_koop) / dt
    koopman_steps = int(round(ratio))
    if koopman_steps <= 0 or abs(ratio - koopman_steps) > 1e-5:
        return None

    repeat_steps = (t.shape[0] + koopman_steps - 1) // koopman_steps
    return model(
        u_0,
        koopman_steps=koopman_steps,
        repeat_steps=repeat_steps,
        backprop_steps=None,
        sow=False,
        dt=dt,
        rollout_type=rollout_type,
    )[:, : len(t)]


@partial(nnx.jit, static_argnames=("dt_koop", "physical"))
def windowed_rollout(model, u_0, t, *, dt_koop, physical):
    """Evaluate a continuous-time model at arbitrary times.

    Predictions are made from an anchor latent state that advances in steps of
    ``dt_koop``. With ``physical`` the anchor is decoded and re-encoded at each
    step. A time on a step boundary, up to rounding, belongs to the step that it
    ends, as in the rollout on a regular grid.

    The times may have any order and spacing. One compiled program serves every
    set of times of the same length. It cannot be differentiated in reverse
    mode.
    """
    resolution = _resolution_from_state(model, u_0)
    network = model.latent_evolution_network
    latent = model.encode(u_0)
    # In "trajectory" mode the eigenvalues of the initial state are kept for the
    # whole rollout. Otherwise every evolution derives them from its anchor.
    context = (
        model.spectral_context(latent)
        if model.eigval_refresh_mode == "trajectory"
        else None
    )

    def evolve(anchor, time):
        return model.evolve_latent(anchor, time[None], spectral_context=context)

    def advance(carry):
        anchor, window = carry
        evolved = evolve(anchor, jnp.asarray(dt_koop, dtype=t.dtype))
        if physical:
            anchor = model.encode(
                model.decode(evolved, resolution=resolution)[:, 0]
            )
        else:
            anchor = network.last_step(evolved)
        return anchor, window + 1

    def predict(carry, time):
        window = jnp.ceil(time / dt_koop - BOUNDARY_TOLERANCE).astype(jnp.int32)
        window = jnp.maximum(window - 1, 0)
        carry = jax.lax.while_loop(lambda c: c[1] < window, advance, carry)
        anchor, current = carry
        evolved = evolve(anchor, time - current * dt_koop)
        return carry, model.decode(evolved, resolution=resolution)[:, 0]

    # The anchor only moves forward, so visit the times in ascending order.
    order = jnp.argsort(t)
    _, predictions = jax.lax.scan(predict, (latent, jnp.int32(0)), t[order])
    return jnp.moveaxis(predictions[jnp.argsort(order)], 0, 1)


def inference(
    model,
    u_0,
    t,
    *,
    dt_koop=None,
    interpolation_method="linear",
    rollout_type=None,
):
    t = jnp.asarray(t)
    rollout_type = model.rollout_type if rollout_type is None else rollout_type
    if rollout_type not in {"physical", "latent", "no_rollout"}:
        raise ValueError(
            "rollout_type must be 'physical', 'latent', or 'no_rollout'."
        )

    if model.latent_evolution_network.is_discrete:
        return discrete_interpolated(
            model,
            u_0,
            t,
            dt_koop=dt_koop,
            rollout_type=rollout_type,
            interpolation_method=interpolation_method,
        )

    if rollout_type == "no_rollout":
        return continuous_direct(model, u_0, t)

    dt_koop = model.dt_koop if dt_koop is None else dt_koop
    # One synchronization supplies every subsequent Python-side planning
    # decision (regular-grid detection, direct/windowed choice, and bins).
    t_host = np.asarray(t)
    if t.ndim != 1 or t.shape[0] == 0 or not np.all(np.isfinite(t_host)):
        raise ValueError("Inference times must be a non-empty, finite 1D array.")
    if not jnp.issubdtype(t.dtype, jnp.inexact):
        t = t.astype(jnp.float32)
        t_host = t_host.astype(np.float32)
    even_rollout = evenly_spaced_rollout(
        model,
        u_0,
        t,
        dt_koop=dt_koop,
        rollout_type=rollout_type,
        t_host=t_host,
    )
    if even_rollout is not None:
        return even_rollout

    if dt_koop >= np.max(t_host):
        return continuous_direct(model, u_0, t)

    if not dt_koop > 0:
        raise ValueError("dt_koop must be positive.")
    return windowed_rollout(
        model,
        u_0,
        t,
        dt_koop=float(dt_koop),
        physical=rollout_type == "physical",
    )
