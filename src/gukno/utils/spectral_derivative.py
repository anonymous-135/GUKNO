import jax.numpy as jnp

def _spectral_derivative_1d(u, dx, axis=-1):
    """
    Compute the spectral derivative of u along the specified axis.
    """
    N = u.shape[axis]
    shape = [1] * u.ndim
    shape[axis] = N
    k = jnp.fft.fftfreq(N, d=dx) * 2 * jnp.pi
    k = k.reshape(shape)
    u_hat = jnp.fft.fft(u, axis=axis)
    du_hat = 1j * k * u_hat
    du = jnp.fft.ifft(du_hat, axis=axis)
    return du

def _normalize_axis(axis):
    if isinstance(axis, int):
        return (axis,)
    return tuple(axis)

def spectral_derivative(u, dx, axis=-1):
    """
    Compute the spectral derivative of u along one or more axes.

    Parameters
    ----------
    u : array
        Input field.
    dx : float or sequence of floats
        Grid spacing per axis.
    axis : int or tuple of ints
        Axis or axes along which to differentiate.
    """
    axes = _normalize_axis(axis)

    if not isinstance(dx, (tuple, list)):
        dx = (dx,) * len(axes)

    out = u
    for ax, d in zip(axes, dx):
        out = _spectral_derivative_1d(out, d, ax)

    return out