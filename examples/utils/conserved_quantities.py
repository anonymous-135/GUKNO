import jax.numpy as jnp

from gukno.utils import central_differences
from gukno.utils.spectral_derivative import spectral_dx, spectral_dxx

DERIVATIVE_METHODS = ("central_difference", "spectral")


def first_derivative(u, dx, *, axis, order, method):
    if method == "spectral":
        return spectral_dx(u, dx, axis=axis)
    if method == "central_difference":
        return central_differences.dx(u, dx, order=order, axis=axis)
    raise ValueError(f"derivative_method must be one of {DERIVATIVE_METHODS}, got {method!r}")


def second_derivative(u, dx, *, axis, order, method):
    if method == "spectral":
        return spectral_dxx(u, dx, axis=axis)
    if method == "central_difference":
        return central_differences.dxx(u, dx, order=order, axis=axis)
    raise ValueError(f"derivative_method must be one of {DERIVATIVE_METHODS}, got {method!r}")


def spectral_derivative(u, dx, axis=-1):
    """Compute a periodic spectral derivative along one axis."""
    n = u.shape[axis]
    shape = [1] * u.ndim
    shape[axis] = n
    k = jnp.fft.fftfreq(n, d=dx).reshape(shape) * 2 * jnp.pi
    u_hat = jnp.fft.fft(u, axis=axis)
    return jnp.fft.ifft(1j * k * u_hat, axis=axis)


def normalize_axes(axes=None, axis=None, x_axis=None, y_axis=None):
    if axes is not None:
        return (axes,) if isinstance(axes, int) else tuple(axes)
    if axis is not None:
        return (axis,)
    if x_axis is not None and y_axis is not None:
        return (y_axis, x_axis)
    return (-1,)


def conserved_quantity_error(
    fn,
    u,
    u_0,
    dx=1.0,
    *,
    axes=None,
    axis=None,
    x_axis=None,
    y_axis=None,
):
    """Squared relative error for a conserved quantity evaluated along time."""
    numerator, denominator = conserved_quantity_error_terms(
        fn,
        u,
        u_0,
        dx=dx,
        axes=axes,
        axis=axis,
        x_axis=x_axis,
        y_axis=y_axis,
    )
    return numerator / denominator


def conserved_quantity_error_terms(
    fn,
    u,
    u_0,
    dx=1.0,
    *,
    axes=None,
    axis=None,
    x_axis=None,
    y_axis=None,
):
    """Return squared drift and squared initial scale before reduction."""
    axes = normalize_axes(axes=axes, axis=axis, x_axis=x_axis, y_axis=y_axis)
    conserved_quantity = fn(u, dx=dx, axes=axes)
    conserved_quantity_0 = fn(jnp.expand_dims(u_0, 1), dx=dx, axes=axes)
    diff = conserved_quantity - conserved_quantity_0

    numerator = (diff.conj() * diff).real
    denominator = (conserved_quantity_0.conj() * conserved_quantity_0).real
    return numerator, denominator
