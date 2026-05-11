from __future__ import annotations

import interpax
from flax import nnx
import jax.numpy as jnp


def _resolution_from_state(model, u):
    return u.shape[-model.spatial_dims - 1 : -1]


def _decode_evolved(model, u_0, t):
    encoded = model.encode(u_0)
    evolved = model.evolve_latent(encoded, t)
    return model.decode(evolved, resolution=_resolution_from_state(model, u_0))


def discrete_interpolated(model, u_0, t, *, interpolation_method="akima"):
    t = jnp.asarray(t)
    steps = max(1, int(jnp.ceil(t[-1] / model.dt)))
    t_knots = jnp.arange(0, steps + 1, dtype=t.dtype) * model.dt

    u_pred = model(
        u_0,
        koopman_steps=steps,
        repeat_steps=1,
        backprop_steps=steps,
        dt=model.dt,
    )
    u_knots = jnp.concatenate([u_0[:, None], u_pred], axis=1)

    u_pred_interpolated = interpax.interp1d(
        t,
        t_knots,
        jnp.moveaxis(u_knots, 1, 0),
        method=interpolation_method,
    )
    return jnp.moveaxis(u_pred_interpolated, 0, 1)


@nnx.jit
def continuous_direct(model, u_0, t):
    return _decode_evolved(model, u_0, t)


def evenly_spaced_rollout(model, u_0, t, *, dt_koop):
    if t.ndim != 1 or t.shape[0] == 0:
        return None

    dts = jnp.diff(jnp.concatenate([jnp.asarray([0.0], dtype=t.dtype), t]))
    if not bool(jnp.isfinite(dt_koop)) or not bool(jnp.allclose(dts, dts[0])):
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
    )[:, : len(t)]


def _window_bins(t, dt_koop):
    if not jnp.all(jnp.diff(t) > 0):
        raise ValueError(
            "Time points must be sorted in ascending order for inference when dt_koop < max(t)."
        )
    bins = jnp.maximum(jnp.ceil(t / dt_koop).astype(int) - 1, 0)
    return bins, jnp.unique(bins)


def _integer_koopman_steps(model, dt_koop):
    ratio = float(dt_koop) / float(model.dt)
    koopman_steps = int(round(ratio))
    if koopman_steps <= 0 or abs(ratio - koopman_steps) > 1e-5:
        return None
    return koopman_steps


def _advance_latent_anchor(model, latent, *, dt_koop_step, koopman_steps):
    if koopman_steps is None:
        return model.latent_state.last_step(model.evolve_latent(latent, dt_koop_step))
    time = jnp.linspace(model.dt, model.dt * koopman_steps, koopman_steps)
    return model.latent_state.last_step(model.evolve_latent(latent, time))


def continuous_windowed_latent(model, u_0, t, *, dt_koop):
    dt_koop_step = jnp.asarray([dt_koop], dtype=t.dtype)
    koopman_steps = _integer_koopman_steps(model, dt_koop)
    bins, unique_bins = _window_bins(t, dt_koop)

    latent = model.encode(u_0)
    u_pred = []
    current_bin = 0
    for i, bin_idx in enumerate(unique_bins):
        bin_idx = int(bin_idx)
        while current_bin < bin_idx:
            latent = _advance_latent_anchor(
                model,
                latent,
                dt_koop_step=dt_koop_step,
                koopman_steps=koopman_steps,
            )
            current_bin += 1

        chunk = t[bins == bin_idx] - bin_idx * dt_koop
        evolved = model.evolve_latent(latent, chunk)
        u_pred.append(model.decode(evolved, resolution=_resolution_from_state(model, u_0)))

        if i < len(unique_bins) - 1:
            latent = _advance_latent_anchor(
                model,
                latent,
                dt_koop_step=dt_koop_step,
                koopman_steps=koopman_steps,
            )
            current_bin += 1

    return jnp.concatenate(u_pred, axis=1)


def continuous_windowed_physical(model, u_0, t, *, dt_koop):
    dt_koop_step = jnp.asarray([dt_koop], dtype=t.dtype)
    koopman_steps = _integer_koopman_steps(model, dt_koop)
    bins, unique_bins = _window_bins(t, dt_koop)

    def advance_anchor(u):
        if koopman_steps is None:
            return _decode_evolved(model, u, dt_koop_step).squeeze(1)
        return model(
            u,
            koopman_steps=koopman_steps,
            repeat_steps=1,
            sow=False,
            dt=model.dt,
        )[:, -1]

    u_pred = []
    current_bin = 0
    for i, bin_idx in enumerate(unique_bins):
        bin_idx = int(bin_idx)
        while current_bin < bin_idx:
            u_0 = advance_anchor(u_0)
            current_bin += 1

        chunk = t[bins == bin_idx] - bin_idx * dt_koop
        u_pred.append(_decode_evolved(model, u_0, chunk))

        if i < len(unique_bins) - 1:
            u_0 = advance_anchor(u_0)
            current_bin += 1

    return jnp.concatenate(u_pred, axis=1)


def continuous_windowed(model, u_0, t, *, dt_koop, rollout_type):
    if rollout_type == "latent":
        return continuous_windowed_latent(model, u_0, t, dt_koop=dt_koop)
    return continuous_windowed_physical(model, u_0, t, dt_koop=dt_koop)


def inference(
    model,
    u_0,
    t,
    *,
    dt_koop=None,
    interpolation_method="akima",
    rollout_type=None,
):
    t = jnp.asarray(t)
    rollout_type = model.rollout_type if rollout_type is None else rollout_type

    if rollout_type == "no_rollout":
        return continuous_direct(model, u_0, t)

    if model.latent_state.is_discrete:
        return discrete_interpolated(
            model,
            u_0,
            t,
            interpolation_method=interpolation_method,
        )

    dt_koop = model.dt_koop if dt_koop is None else dt_koop
    even_rollout = evenly_spaced_rollout(model, u_0, t, dt_koop=dt_koop)
    if even_rollout is not None:
        return even_rollout

    if dt_koop >= jnp.max(t):
        return continuous_direct(model, u_0, t)

    return continuous_windowed(model, u_0, t, dt_koop=dt_koop, rollout_type=rollout_type)
