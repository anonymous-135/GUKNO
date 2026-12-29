import jax.numpy as jnp
from .integrate import integrate
from jax.lax import stop_gradient
from .spectral_derivative import spectral_derivative

def mse(pred, true, axis = -1, method="riemann", dx=None, periodic=True, keepdims=False):
    diff = pred - true
    integrand = (diff.conj() * diff).real # written like this to support complex numbers
    return integrate(integrand, axis=axis, method=method, dx=dx, periodic=periodic, keepdims=keepdims)

def nmse(pred, true, axis = -1, method="riemann", dx=None, periodic=True, eps=1e-6):
    nominator = mse(pred, true, axis=axis, method=method, dx=dx, periodic=periodic)
    denominator = stop_gradient(mse(0., true, axis=axis, method=method, dx=dx, periodic=periodic)) + eps
    return nominator / denominator

def h1_mse(pred, true, axis = -1, method="riemann", dx=None, periodic=True):
    """Squared H1 error: ||e||^2 + sum_j ||d_j e||^2 over the spatial axes, with
    each partial derivative computed spectrally along its own axis."""
    axes = (axis,) if isinstance(axis, int) else tuple(axis)
    spacings = dx if isinstance(dx, (tuple, list)) else (dx,) * len(axes)
    total = mse(pred, true, axis=axis, method=method, dx=dx, periodic=periodic)
    for ax, d in zip(axes, spacings):
        pred_x = spectral_derivative(pred, d, axis=ax)
        true_x = spectral_derivative(true, d, axis=ax)
        total = total + mse(pred_x, true_x, axis=axis, method=method, dx=dx, periodic=periodic)
    return total

def h1_nmse(pred, true, axis = -1, method="riemann", dx=None, periodic=True, eps=1e-6):
    nominator = h1_mse(pred, true, axis=axis, method=method, dx=dx)
    denominator = stop_gradient(h1_mse(jnp.zeros_like(true), true, axis=axis, method=method, dx=dx)) + eps
    return nominator / denominator

def fourier_mse(pred, true, axis = -1, dx=None, modes_ratio = [None, None]):
    # Support both single axis and multiple axes
    axes = (axis,) if isinstance(axis, int) else tuple(axis)

    if len(axes) == 1:
        pred_hat = jnp.fft.fft(pred, axis=axes[0])
        true_hat = jnp.fft.fft(true, axis=axes[0])
    else:
        pred_hat = jnp.fft.fftn(pred, axes=axes)
        true_hat = jnp.fft.fftn(true, axes=axes)

    diff_hat = (pred_hat - true_hat)
    fourier_coefficients_abs2 = (diff_hat.conj() * diff_hat).real

    # Filter frequencies based on ratio
    low_ratio, high_ratio = modes_ratio
    if low_ratio is not None or high_ratio is not None:
        low_ratio = low_ratio or 0.
        high_ratio = high_ratio or 1.
        f_norm = 0.
        for ax in axes:
            n = pred_hat.shape[ax]
            f = jnp.abs(jnp.fft.fftfreq(n)) / 0.5
            shape = [1] * pred_hat.ndim
            shape[ax] = n
            f_norm = jnp.maximum(f_norm, f.reshape(shape))

        mask = (f_norm >= low_ratio) & (f_norm <= high_ratio)
        fourier_coefficients_abs2 = jnp.where(mask, fourier_coefficients_abs2, 0.)
    N_tot = jnp.prod(jnp.array([pred_hat.shape[ax] for ax in axes]))
    dx = dx or 1.0 / N_tot
    return dx**len(axes) / N_tot * fourier_coefficients_abs2.sum(axes)

def fourier_nmse(pred, true, axis = -1, dx=None, modes_ratio = [None, None], eps=1e-6):
    nominator = fourier_mse(pred, true, axis=axis, dx=dx, modes_ratio=modes_ratio)
    denominator = stop_gradient(fourier_mse(jnp.zeros_like(true), true, axis=axis, dx=dx, modes_ratio=modes_ratio)) + eps
    return nominator / denominator

def aggregate(y, axis=-1, method="mean"):
    if method == "mean":
        return y.mean(axis)
    elif method == "sum":
        return y.sum(axis)
    elif method == "geometric_mean":
        return jnp.exp(jnp.log(y).mean(axis))
    else:
        raise ValueError("Invalid method. Choose 'mean', 'sum', or 'geometric_mean'.")
