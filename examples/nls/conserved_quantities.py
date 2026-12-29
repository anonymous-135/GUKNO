from gukno.utils.integrate import integrate
from examples.utils.conserved_quantities import (
    conserved_quantity_error,
    first_derivative,
    second_derivative,
)


FINITE_DIFFERENCE_ORDER = 4


def _axis(axes, axis=None):
    if axis is not None:
        return axis
    axes = (axes,) if isinstance(axes, int) else tuple(axes)
    if len(axes) != 1:
        raise ValueError(f"NLS conserved quantities expect one spatial axis, got {axes}.")
    return axes[0]


def H(
    u,
    dx=1.0,
    axes=(-1,),
    axis=None,
    derivative_order=FINITE_DIFFERENCE_ORDER,
    derivative_method="central_difference",
):
    """Discrete defocusing-NLS Hamiltonian on a periodic grid.

    The integration-by-parts form uses a centered second derivative and, unlike
    a squared centered first derivative, still detects the even-grid Nyquist
    mode.  Its continuum limit is
    ``integral(0.5 * |u_x|^2 + 0.25 * |u|^4) dx``.
    """
    axis = _axis(axes, axis=axis)
    u_xx = second_derivative(
        u,
        dx,
        order=derivative_order,
        method=derivative_method,
        axis=axis,
    )
    density = (u * u.conj()).real
    integrand = -0.5 * (u.conj() * u_xx).real + 0.25 * density**2
    return integrate(integrand, axis=axis, dx=dx)


def N(u, dx=1.0, axes=(-1,), axis=None):
    integrand = 0.5 * (u * u.conj()).real
    return integrate(integrand, axis=_axis(axes, axis=axis), dx=dx)


def P(
    u,
    dx=1.0,
    axes=(-1,),
    axis=None,
    derivative_order=FINITE_DIFFERENCE_ORDER,
    derivative_method="central_difference",
):
    """Periodic finite-difference NLS momentum diagnostic."""
    axis = _axis(axes, axis=axis)
    u_x = first_derivative(
        u,
        dx,
        order=derivative_order,
        method=derivative_method,
        axis=axis,
    )
    integrand = (u.conj() * u_x).imag
    return integrate(integrand, axis=axis, dx=dx)
