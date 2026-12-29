from __future__ import annotations

from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples.kdv.conserved_quantities import H as kdv_H
from examples.kdv.conserved_quantities import M as kdv_M
from examples.kdv.conserved_quantities import N as kdv_N
from examples.nls.conserved_quantities import H as nls_H
from examples.nls.conserved_quantities import N as nls_N
from examples.nls.conserved_quantities import P as nls_P
from examples.zk.conserved_quantities import H as zk_H
from examples.zk.conserved_quantities import N as zk_N
from gukno.utils.central_differences import dx as finite_difference_dx
from gukno.utils.central_differences import dxx as finite_difference_dxx


FINITE_DIFFERENCE_ORDER = 4


def _relative_hamiltonian_rate(hamiltonian, state, vector_field):
    rate = jax.jvp(hamiltonian, (state,), (vector_field,))[1]
    gradient = jax.grad(hamiltonian)(state)
    scale = jnp.linalg.norm(gradient) * jnp.linalg.norm(vector_field)
    return jnp.abs(rate) / (scale + 1e-12)


def test_conserved_quantity_normalizations_on_constant_fields():
    nls_points = 32
    nls_length = 2.0 * np.pi
    nls_spacing = nls_length / nls_points
    nls_value = 0.3 + 0.4j
    nls_state = jnp.full((nls_points,), nls_value, dtype=jnp.complex64)
    nls_density = abs(nls_value) ** 2
    np.testing.assert_allclose(
        nls_H(nls_state, dx=nls_spacing, axes=(-1,)),
        0.25 * nls_length * nls_density**2,
        rtol=2e-6,
        atol=2e-6,
    )
    np.testing.assert_allclose(
        nls_N(nls_state, dx=nls_spacing, axes=(-1,)),
        0.5 * nls_length * nls_density,
        rtol=2e-6,
        atol=2e-6,
    )
    np.testing.assert_allclose(
        nls_P(nls_state, dx=nls_spacing, axes=(-1,)),
        0.0,
        atol=2e-6,
    )

    kdv_points = 32
    kdv_length = 20.0
    kdv_spacing = kdv_length / kdv_points
    kdv_value = 0.25
    kdv_state = jnp.full((kdv_points,), kdv_value)
    np.testing.assert_allclose(
        kdv_H(kdv_state, dx=kdv_spacing, axes=(-1,)),
        kdv_length * kdv_value**3,
        rtol=2e-6,
        atol=2e-6,
    )
    np.testing.assert_allclose(
        kdv_N(kdv_state, dx=kdv_spacing, axes=(-1,)),
        0.5 * kdv_length * kdv_value**2,
        rtol=2e-6,
        atol=2e-6,
    )
    np.testing.assert_allclose(
        kdv_M(kdv_state, dx=kdv_spacing, axes=(-1,)),
        kdv_length * kdv_value,
        rtol=2e-6,
        atol=2e-6,
    )

    num_y, num_x = 12, 16
    length_y, length_x = 6.0, 10.0
    dy, dx = length_y / num_y, length_x / num_x
    zk_value = 0.2
    zk_state = jnp.full((2, num_y, num_x, 1), zk_value)
    zk_area = length_x * length_y
    expected_zk_h = jnp.full((2, 1), -zk_area * zk_value**3)
    expected_zk_n = jnp.full((2, 1), 0.5 * zk_area * zk_value**2)
    np.testing.assert_allclose(
        zk_H(zk_state, dx=dx, dy=dy, axes=(-3, -2)),
        expected_zk_h,
        rtol=2e-6,
        atol=2e-6,
    )
    np.testing.assert_allclose(
        zk_H(zk_state, dx=dx, dy=dy, x_axis=-2, y_axis=-3),
        expected_zk_h,
        rtol=2e-6,
        atol=2e-6,
    )
    np.testing.assert_allclose(
        zk_N(zk_state, dx=dx, dy=dy, axes=(-3, -2)),
        expected_zk_n,
        rtol=2e-6,
        atol=2e-6,
    )


def test_hamiltonians_detect_even_grid_nyquist_modes():
    num_points = 16
    spacing = 2.0 * jnp.pi / num_points
    alternating = 0.1 * (-1.0) ** jnp.arange(num_points)

    np.testing.assert_allclose(
        finite_difference_dx(
            alternating,
            spacing,
            order=FINITE_DIFFERENCE_ORDER,
            axis=-1,
        ),
        0.0,
        atol=1e-7,
    )

    quartic_only = 0.25 * (2.0 * jnp.pi) * 0.1**4
    assert float(
        nls_H(alternating.astype(jnp.complex64), dx=spacing, axes=(-1,))
    ) > float(quartic_only)
    assert float(kdv_H(alternating, dx=spacing, axes=(-1,))) < 0.0

    checkerboard = alternating[:, None] * alternating[None, :]
    assert float(zk_H(checkerboard, dx=spacing, axes=(-2, -1))) > 0.0


def test_nls_quantities_use_matching_finite_differences_and_positive_quartic():
    num_points = 32
    spacing = 2.0 * jnp.pi / num_points
    real_key, imag_key = jax.random.split(jax.random.key(4))
    state = 0.2 * (
        jax.random.normal(real_key, (num_points,))
        + 1j * jax.random.normal(imag_key, (num_points,))
    )
    dxx_state = finite_difference_dxx(
        state,
        spacing,
        order=FINITE_DIFFERENCE_ORDER,
        axis=-1,
    )
    dx_state = finite_difference_dx(
        state,
        spacing,
        order=FINITE_DIFFERENCE_ORDER,
        axis=-1,
    )

    expected_hamiltonian = spacing * jnp.sum(
        -0.5 * jnp.real(state.conj() * dxx_state)
        + 0.25 * jnp.abs(state) ** 4
    )
    expected_momentum = spacing * jnp.sum(jnp.imag(state.conj() * dx_state))

    np.testing.assert_allclose(
        nls_H(state, dx=spacing, axes=(-1,)),
        expected_hamiltonian,
        rtol=2e-6,
        atol=2e-6,
    )
    np.testing.assert_allclose(
        nls_P(state, dx=spacing, axes=(-1,)),
        expected_momentum,
        rtol=2e-6,
        atol=2e-6,
    )

    vector_field = -1j * (dxx_state - jnp.abs(state) ** 2 * state)
    relative_rate = _relative_hamiltonian_rate(
        lambda value: nls_H(value, dx=spacing, axes=(-1,)),
        state,
        vector_field,
    )
    assert float(relative_rate) < 1e-6


def test_kdv_hamiltonian_has_expected_discrete_gradient():
    num_points = 32
    spacing = 2.0 * jnp.pi / num_points
    state = 0.2 * jax.random.normal(jax.random.key(5), (num_points,))
    dxx_state = finite_difference_dxx(
        state,
        spacing,
        order=FINITE_DIFFERENCE_ORDER,
        axis=-1,
    )
    expected_hamiltonian = spacing * jnp.sum(
        state**3 + 0.5 * state * dxx_state
    )

    np.testing.assert_allclose(
        kdv_H(state, dx=spacing, axes=(-1,)),
        expected_hamiltonian,
        rtol=2e-6,
        atol=2e-6,
    )

    gradient = 3.0 * state**2 + dxx_state
    vector_field = -finite_difference_dx(
        gradient,
        spacing,
        order=FINITE_DIFFERENCE_ORDER,
        axis=-1,
    )
    relative_rate = _relative_hamiltonian_rate(
        lambda value: kdv_H(value, dx=spacing, axes=(-1,)),
        state,
        vector_field,
    )
    assert float(relative_rate) < 1e-6


def test_zk_hamiltonian_has_expected_discrete_gradient():
    num_points = 16
    spacing = 2.0 * jnp.pi / num_points
    state = 0.1 * jax.random.normal(
        jax.random.key(6),
        (num_points, num_points),
    )
    dxx_state = finite_difference_dxx(
        state,
        spacing,
        order=FINITE_DIFFERENCE_ORDER,
        axis=-1,
    )
    dyy_state = finite_difference_dxx(
        state,
        spacing,
        order=FINITE_DIFFERENCE_ORDER,
        axis=-2,
    )
    expected_hamiltonian = spacing**2 * jnp.sum(
        -state**3 - 0.5 * state * (dxx_state + dyy_state)
    )

    np.testing.assert_allclose(
        zk_H(state, dx=spacing, axes=(-2, -1)),
        expected_hamiltonian,
        rtol=2e-6,
        atol=2e-6,
    )

    generator_gradient = 3.0 * state**2 + dxx_state + dyy_state
    vector_field = -finite_difference_dx(
        generator_gradient,
        spacing,
        order=FINITE_DIFFERENCE_ORDER,
        axis=-1,
    )
    relative_rate = _relative_hamiltonian_rate(
        lambda value: zk_H(value, dx=spacing, axes=(-2, -1)),
        state,
        vector_field,
    )
    assert float(relative_rate) < 1e-6
