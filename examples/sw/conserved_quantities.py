from gukno.utils.integrate import integrate
from examples.utils.conserved_quantities import conserved_quantity_error


def M(h, dx=1.0, axes=(-2, -1), x_axis=None, y_axis=None):
    if x_axis is not None and y_axis is not None:
        axes = (y_axis, x_axis)
    axes = (axes,) if isinstance(axes, int) else tuple(axes)
    return integrate(h, axis=axes, dx=dx)
