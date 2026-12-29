"""The spectral option of the invariants, against exact values on a coarse grid."""

import jax.numpy as jnp
import numpy as np
import pytest

from examples.kdv.conserved_quantities import H as kdv_H
from examples.nls.conserved_quantities import H as nls_H
from examples.nls.conserved_quantities import P as nls_P
from examples.zk.conserved_quantities import H as zk_H

N = 32
DX = 2 * np.pi / N
X = jnp.arange(N) * DX
K = 6  # high enough that fourth-order differences are visibly wrong


def test_kdv_hamiltonian():
    u = jnp.sin(K * X)  # int u^3 = 0, -1/2 int u_x^2 = -K^2 pi / 2
    exact = -0.5 * K**2 * np.pi
    np.testing.assert_allclose(kdv_H(u, dx=DX, derivative_method="spectral"), exact, rtol=1e-5)
    assert abs(float(kdv_H(u, dx=DX)) / exact - 1) > 1e-3


def test_nls_hamiltonian_and_momentum():
    u = 0.5 * jnp.exp(1j * K * X)
    np.testing.assert_allclose(nls_H(u, dx=DX, derivative_method="spectral"),
                               2 * np.pi * (0.5 * K**2 * 0.25 + 0.25 * 0.0625), rtol=1e-5)
    np.testing.assert_allclose(nls_P(u, dx=DX, derivative_method="spectral"),
                               2 * np.pi * K * 0.25, rtol=1e-5)


def test_zk_hamiltonian():
    x, y = jnp.meshgrid(X, X)
    u = jnp.sin(K * x) * jnp.sin(2 * y)  # 1/2 int |grad u|^2 = (K^2 + 4) pi^2 / 2
    np.testing.assert_allclose(zk_H(u, dx=DX, derivative_method="spectral"),
                               0.5 * (K**2 + 4) * np.pi**2, rtol=1e-5)


def test_the_nyquist_mode_still_counts_in_the_hamiltonian():
    u = 0.1 * (-1.0) ** jnp.arange(N)
    assert float(kdv_H(u, dx=DX, derivative_method="spectral")) < 0.0


def test_unknown_method():
    with pytest.raises(ValueError):
        kdv_H(jnp.ones(N), dx=DX, derivative_method="upwind")
