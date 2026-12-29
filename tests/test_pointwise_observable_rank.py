from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gukno.loss_fns.loss_fns_gukno import (
    _empirical_observable_gram,
    _observable_rank_regularization,
)


def _latent(collapsed: bool, channels=8, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(4, 16, 1)) + 1j * rng.normal(size=(4, 16, 1))
    if collapsed:
        scales = rng.uniform(0.5, 1.5, size=(1, 1, channels))
        field = base * scales
    else:
        field = rng.normal(size=(4, 16, channels)) + 1j * rng.normal(
            size=(4, 16, channels)
        )
    return jnp.asarray(field, dtype=jnp.complex64)


def _penalty(latent, penalty="participation"):
    return _observable_rank_regularization(
        latent,
        mode="pointwise",
        spatial_dims=1,
        max_mode=0,
        centered=False,
        target_rank=4.0,
        penalty=penalty,
    )


def test_pointwise_gram_pools_every_grid_point():
    latent = _latent(collapsed=False)
    flat = np.asarray(latent).reshape(-1, latent.shape[-1])
    expected = flat.conj().T @ flat / flat.shape[0]

    gram = _empirical_observable_gram(
        latent, mode="pointwise", spatial_dims=1, max_mode=0, shrinkage=0.0
    )

    np.testing.assert_allclose(gram, expected, rtol=1e-5, atol=1e-6)


def test_collapsed_latent_is_penalized_and_full_rank_latent_is_not():
    collapsed_penalty, collapsed_rank = _penalty(_latent(collapsed=True))
    full_penalty, full_rank = _penalty(_latent(collapsed=False))

    assert float(collapsed_rank) < 1.2
    assert float(full_rank) > 6.0
    assert float(collapsed_penalty) > 0.4
    assert float(full_penalty) == pytest.approx(0.0, abs=1e-8)


def _nearly_collapsed(noise=0.03, seed=1):
    # Exact collapse is a stationary point of any spectral penalty; trained
    # latents are only close to it (effective rank about 1.1 to 1.4).
    rng = np.random.default_rng(seed)
    base = np.asarray(_latent(collapsed=True))
    extra = rng.normal(size=base.shape) + 1j * rng.normal(size=base.shape)
    return jnp.asarray(base + noise * extra, dtype=jnp.complex64)


def test_logdet_gradient_near_collapse_is_much_larger_than_participation():
    latent = _nearly_collapsed()
    participation = jax.grad(lambda x: _penalty(x)[0])(latent)
    logdet = jax.grad(lambda x: _penalty(x, "logdet")[0])(latent)

    assert float(_penalty(latent)[1]) < 1.5
    assert np.isfinite(np.asarray(logdet)).all()
    assert float(jnp.linalg.norm(logdet)) > 3.0 * float(
        jnp.linalg.norm(participation)
    )


def test_logdet_penalty_step_raises_the_effective_rank():
    latent = _nearly_collapsed()
    penalty = lambda x: _penalty(x, "logdet")[0]

    # For a real function of a complex input, JAX returns the conjugate of the
    # ascent direction, so the descent direction is -conj(grad).
    gradient = jnp.conj(jax.grad(penalty)(latent))
    # A small step along the normalized negative gradient must descend.
    step = 1e-3 * jnp.linalg.norm(latent) / jnp.linalg.norm(gradient)
    stepped = latent - step * gradient

    assert float(penalty(stepped)) < float(penalty(latent))
    assert float(_penalty(stepped)[1]) > float(_penalty(latent)[1])


def test_logdet_penalty_is_zero_for_a_full_rank_latent():
    full, _ = _penalty(_latent(collapsed=False), "logdet")
    collapsed, _ = _penalty(_latent(collapsed=True), "logdet")

    assert float(full) == pytest.approx(0.0, abs=1e-6)
    assert float(collapsed) > 0.1


def test_logdet_floor_sets_how_much_variance_counts_as_occupied():
    # Eigenvalues 1, 1e-2 and 1e-4 times the mean: a tiny floor is satisfied
    # by the 1e-2 direction, a floor of 0.1 is not.
    rng = np.random.default_rng(7)
    scales = np.asarray([3.0, 0.3, 0.03, 0.003, 0.0003, 0.0003, 0.0003, 0.0003])
    field = (
        rng.normal(size=(8, 64, 8)) + 1j * rng.normal(size=(8, 64, 8))
    ) * scales
    latent = jnp.asarray(field, dtype=jnp.complex64)

    def penalty(floor):
        return float(
            _observable_rank_regularization(
                latent,
                mode="pointwise",
                spatial_dims=1,
                max_mode=0,
                centered=False,
                target_rank=4.0,
                penalty="logdet",
                logdet_floor=floor,
            )[0]
        )

    assert penalty(0.1) > penalty(1e-3)
