from gukno.utils.integrate import integrate
from examples.utils.conserved_quantities import conserved_quantity_error, spectral_derivative


def _xy_axes(axes, x_axis=None, y_axis=None):
    if x_axis is not None and y_axis is not None:
        return x_axis, y_axis
    axes = (axes,) if isinstance(axes, int) else tuple(axes)
    if len(axes) != 2:
        raise ValueError(f"ZK conserved quantities expect two spatial axes, got {axes}.")
    y_axis, x_axis = axes
    return x_axis, y_axis


def H(u, dx=1.0, axes=(-2, -1), x_axis=None, y_axis=None):
    x_axis, y_axis = _xy_axes(axes, x_axis=x_axis, y_axis=y_axis)
    u_y = spectral_derivative(u, dx=dx, axis=y_axis)
    u_x = spectral_derivative(u, dx=dx, axis=x_axis)
    integrand = 0.5*(u_x**2 + u_y**2) - u**3
    return integrate(integrand, axis=axes, dx=dx)


def N(u, dx=1.0, axes=(-2, -1), x_axis=None, y_axis=None):
    if x_axis is not None and y_axis is not None:
        axes = (y_axis, x_axis)
    integrand = 0.5 * u**2
    return integrate(integrand, axis=axes, dx=dx)
