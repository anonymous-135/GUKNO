import jax.numpy as jnp

from examples.utils.conserved_quantities import (
    conserved_quantity_error,
    second_derivative,
)


FINITE_DIFFERENCE_ORDER = 4


def _xy_axes(axes, x_axis=None, y_axis=None):
    if (x_axis is None) != (y_axis is None):
        raise ValueError("ZK conserved quantities require both x_axis and y_axis.")
    if x_axis is not None and y_axis is not None:
        return x_axis, y_axis, (y_axis, x_axis)
    axes = (axes,) if isinstance(axes, int) else tuple(axes)
    if len(axes) != 2:
        raise ValueError(f"ZK conserved quantities expect two spatial axes, got {axes}.")
    y_axis, x_axis = axes
    return x_axis, y_axis, axes


def H(
    u,
    dx=1.0,
    axes=(-2, -1),
    x_axis=None,
    y_axis=None,
    dy=None,
    derivative_order=FINITE_DIFFERENCE_ORDER,
    derivative_method="central_difference",
    eta=6.0,
):
    """Periodic finite-difference ZK Hamiltonian.

    This integration-by-parts form uses a centered Laplacian and remains
    sensitive to even-grid Nyquist modes that a squared centered first
    derivative would miss.
    """
    x_axis, y_axis, spatial_axes = _xy_axes(
        axes,
        x_axis=x_axis,
        y_axis=y_axis,
    )
    dy = dx if dy is None else dy
    u_xx = second_derivative(
        u,
        dx,
        order=derivative_order,
        method=derivative_method,
        axis=x_axis,
    )
    u_yy = second_derivative(
        u,
        dy,
        order=derivative_order,
        method=derivative_method,
        axis=y_axis,
    )
    integrand = -0.5 * u * (u_xx + u_yy) - (eta / 6.0) * u**3
    return dx * dy * jnp.sum(integrand, axis=spatial_axes)


def N(
    u,
    dx=1.0,
    axes=(-2, -1),
    x_axis=None,
    y_axis=None,
    dy=None,
):
    _, _, spatial_axes = _xy_axes(
        axes,
        x_axis=x_axis,
        y_axis=y_axis,
    )
    dy = dx if dy is None else dy
    integrand = 0.5 * u**2
    return dx * dy * jnp.sum(integrand, axis=spatial_axes)
