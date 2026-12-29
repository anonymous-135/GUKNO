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

    Several axes are differentiated in turn, which gives the mixed derivative
    (d_x d_y u), not the gradient. For a gradient, call this once per axis.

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


def _wavenumbers(u, dx, axis):
    n = u.shape[axis]
    shape = [1] * u.ndim
    shape[axis] = n
    return (jnp.fft.fftfreq(n, d=dx) * 2 * jnp.pi).reshape(shape)


def _apply_multiplier(u, multiplier, axis):
    out = jnp.fft.ifft(multiplier * jnp.fft.fft(u, axis=axis), axis=axis)
    return out if jnp.iscomplexobj(u) else out.real


def spectral_dx(u, dx, axis=-1):
    """Periodic first derivative along one axis; real for real input. On an even grid
    the Nyquist mode is dropped, as its first derivative has no defined sign."""
    n = u.shape[axis]
    k = _wavenumbers(u, dx, axis)
    if n % 2 == 0:
        k = jnp.where(jnp.arange(n).reshape(k.shape) == n // 2, 0.0, k)
    return _apply_multiplier(u, 1j * k, axis)


def spectral_dxx(u, dx, axis=-1):
    """Periodic second derivative along one axis; real for real input."""
    return _apply_multiplier(u, -_wavenumbers(u, dx, axis) ** 2, axis)
