from gukno.utils.integrate import integrate
from examples.utils.conserved_quantities import (
    conserved_quantity_error,
    second_derivative,
)


FINITE_DIFFERENCE_ORDER = 4


def _axis(axes, axis=None):
    if axis is not None:
        return axis
    axes = (axes,) if isinstance(axes, int) else tuple(axes)
    if len(axes) != 1:
        raise ValueError(f"KdV conserved quantities expect one spatial axis, got {axes}.")
    return axes[0]


def H(
    u,
    dx=1.0,
    axes=(-1,),
    axis=None,
    derivative_order=FINITE_DIFFERENCE_ORDER,
    derivative_method="central_difference",
):
    """Periodic finite-difference KdV Hamiltonian.

    This integration-by-parts form is the discrete Hamiltonian associated with
    the centered second derivative supplied here.  It is preferable to
    ``-0.5 * dx(u) ** 2`` because the independently constructed first- and
    second-derivative stencils do not form an exact adjoint pair, and the first
    derivative has a null at the even-grid Nyquist mode.
    """
    axis = _axis(axes, axis=axis)
    u_xx = second_derivative(
        u,
        dx,
        order=derivative_order,
        method=derivative_method,
        axis=axis,
    )
    integrand = u**3 + 0.5 * u * u_xx
    return integrate(integrand, axis=axis, dx=dx)


def M(u, dx=1.0, axes=(-1,), axis=None):
    return integrate(u, axis=_axis(axes, axis=axis), dx=dx)


def N(u, dx=1.0, axes=(-1,), axis=None):
    integrand = 0.5 * u**2
    return integrate(integrand, axis=_axis(axes, axis=axis), dx=dx)
