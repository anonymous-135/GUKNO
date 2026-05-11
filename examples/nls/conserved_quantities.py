import jax.numpy as jnp

from gukno.utils.integrate import integrate
from examples.utils.conserved_quantities import conserved_quantity_error, spectral_derivative


def _axis(axes, axis=None):
    if axis is not None:
        return axis
    axes = (axes,) if isinstance(axes, int) else tuple(axes)
    if len(axes) != 1:
        raise ValueError(f"NLS conserved quantities expect one spatial axis, got {axes}.")
    return axes[0]


def H(u, dx=1.0, axes=(-1,), axis=None):
    axis = _axis(axes, axis=axis)
    u_x = spectral_derivative(u, dx=dx, axis=axis)
    integrand = 0.5 * (u_x * u_x.conj()).real - 0.25 * (u * u.conj()).real**2
    return integrate(integrand, axis=axis, dx=dx)


def N(u, dx=1.0, axes=(-1,), axis=None):
    integrand = 0.5 * (u * u.conj()).real
    return integrate(integrand, axis=_axis(axes, axis=axis), dx=dx)
