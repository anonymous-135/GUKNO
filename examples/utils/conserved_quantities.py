import jax.numpy as jnp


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
    axes = normalize_axes(axes=axes, axis=axis, x_axis=x_axis, y_axis=y_axis)
    conserved_quantity = fn(u, dx=dx, axes=axes)
    conserved_quantity_0 = fn(jnp.expand_dims(u_0, 1), dx=dx, axes=axes)
    diff = conserved_quantity - conserved_quantity_0

    numerator = (diff.conj() * diff).real
    denominator = (conserved_quantity_0.conj() * conserved_quantity_0).real
    return numerator / denominator
