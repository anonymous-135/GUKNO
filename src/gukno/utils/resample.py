"""Interpolate fields between uniform spatial grids."""

from __future__ import annotations

from collections.abc import Sequence

import interpax
import jax.numpy as jnp


def resample_spatial(
    u: jnp.ndarray,
    shape: Sequence[int],
    *,
    periodic: bool,
    method: str = "linear",
) -> jnp.ndarray:
    """Interpolate ``(batch, *space, channels)`` to ``(batch, *shape, channels)``.

    A periodic grid samples ``[0, L)``, without the right end, and wraps around.
    A non-periodic grid includes both ends. Axes are interpolated one at a time.
    ``method`` is an ``interpax`` method or ``"fourier"``, which evaluates the
    trigonometric interpolant (periodic grids, upsampling only).
    """
    if len(shape) != u.ndim - 2:
        raise ValueError(
            f"Target shape {tuple(shape)} does not match the {u.ndim - 2} "
            "spatial dimensions of the input."
        )

    for axis, size in enumerate(shape, start=1):
        current = u.shape[axis]
        if current == size:
            continue
        if method == "fourier":
            if not periodic:
                raise ValueError("Fourier interpolation needs a periodic grid.")
            u = _fourier_upsample(u, axis, size)
            continue
        source, query = (
            jnp.linspace(0.0, 1.0, points, endpoint=not periodic)
            for points in (current, size)
        )
        boundary = {"period": 1.0} if periodic else {"extrap": True}
        values = interpax.interp1d(
            query,
            source,
            jnp.moveaxis(u, axis, 0),
            method=method,
            **boundary,
        )
        u = jnp.moveaxis(values, 0, axis)
    return u


def _fourier_upsample(u: jnp.ndarray, axis: int, size: int) -> jnp.ndarray:
    """Pad the spectrum of ``u`` along ``axis`` with zeros up to ``size`` points."""
    points = u.shape[axis]
    if size < points:
        raise ValueError(f"Fourier interpolation cannot go from {points} to {size} points.")
    spectrum = jnp.moveaxis(jnp.fft.fft(u, axis=axis), axis, -1)
    half = (points + 1) // 2  # non-negative frequencies below Nyquist
    padded = jnp.zeros((*spectrum.shape[:-1], size), spectrum.dtype)
    padded = padded.at[..., :half].set(spectrum[..., :half])
    if half > 1:
        padded = padded.at[..., -(half - 1):].set(spectrum[..., -(half - 1):])
    if points % 2 == 0:  # split the Nyquist mode, so that real fields stay real
        nyquist = spectrum[..., half] / 2
        padded = padded.at[..., half].add(nyquist).at[..., size - half].add(nyquist)
    out = jnp.moveaxis(jnp.fft.ifft(padded, axis=-1) * (size / points), -1, axis)
    return out if jnp.iscomplexobj(u) else out.real
