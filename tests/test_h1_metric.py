"""The H1 metric uses the full gradient, also with several spatial axes."""

import jax.numpy as jnp
import numpy as np

from gukno.utils.error_metrics import h1_mse, h1_nmse

N = 32
DX = 2 * np.pi / N
X = jnp.arange(N) * DX


def test_h1_1d_matches_exact_norm():
    u = jnp.sin(3 * X)
    # ||u||^2 = pi, ||u_x||^2 = 9 pi
    np.testing.assert_allclose(h1_mse(u, 0 * u, axis=-1, dx=DX), 10 * np.pi, rtol=1e-4)


def test_h1_2d_sums_the_partial_derivatives():
    x, y = jnp.meshgrid(X, X, indexing="ij")
    area = 2 * np.pi**2
    # depends on one coordinate only: the mixed derivative vanishes, the gradient does not
    for u in (jnp.sin(3 * x), jnp.sin(3 * y)):
        np.testing.assert_allclose(h1_mse(u, 0 * u, axis=(0, 1), dx=DX), 10 * area, rtol=1e-4)
    # sin(3x) sin(2y): ||u||^2 = pi^2, |grad|^2 adds (9 + 4) pi^2
    u = jnp.sin(3 * x) * jnp.sin(2 * y)
    np.testing.assert_allclose(h1_mse(u, 0 * u, axis=(0, 1), dx=DX), 14 * np.pi**2, rtol=1e-4)


def test_h1_nmse_2d_with_batch_time_and_channel_axes():
    x, y = jnp.meshgrid(X, X, indexing="ij")
    true = jnp.sin(x)[None, None, ..., None]
    pred = true + 0.1 * jnp.sin(3 * y)[None, None, ..., None]
    # error 0.01 * 10, target 1 + 1
    np.testing.assert_allclose(h1_nmse(pred, true, axis=(-3, -2), dx=DX),
                               np.full((1, 1, 1), 0.05), rtol=1e-3)
