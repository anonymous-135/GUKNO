"""Fourier interpolation in space and the evaluation script's interpolator names."""

from __future__ import annotations

import sys
from pathlib import Path

import interpax
import jax.numpy as jnp
import numpy as np
import pytest

from gukno.utils.resample import resample_spatial

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paper_eval  # noqa: E402


def _band_limited(*shape, complex_valued=False):
    grid = np.meshgrid(*[2 * np.pi * np.arange(n) / n for n in shape], indexing="ij")
    u = 0.3 + sum(np.sin(5 * x + i) + np.cos(7 * x) for i, x in enumerate(grid))
    u = u * np.cos(2 * grid[-1])
    if complex_valued:
        return jnp.asarray(u + 1j * np.exp(1j * 3 * grid[0]), jnp.complex64)[None, ..., None]
    return jnp.asarray(u, jnp.float32)[None, ..., None]


@pytest.mark.parametrize("complex_valued", [False, True])
@pytest.mark.parametrize("coarse,fine", [((32,), (256,)), ((33,), (99,)), ((32, 24), (128, 96))])
def test_band_limited_fields_are_reproduced(coarse, fine, complex_valued):
    out = resample_spatial(_band_limited(*coarse, complex_valued=complex_valued), fine,
                           periodic=True, method="fourier")
    expected = _band_limited(*fine, complex_valued=complex_valued)
    assert out.dtype == expected.dtype
    np.testing.assert_allclose(out, expected, atol=1e-5)


def test_grid_points_are_kept_also_for_rough_fields():
    u = jnp.asarray(np.random.default_rng(0).normal(size=(2, 16, 1)), jnp.float32)
    out = resample_spatial(u, (64,), periodic=True, method="fourier")
    np.testing.assert_allclose(out[:, ::4], u, atol=1e-5)


def test_unsupported_fourier_resampling_is_rejected():
    with pytest.raises(ValueError):
        resample_spatial(jnp.zeros((1, 8, 1)), (16,), periodic=False, method="fourier")
    with pytest.raises(ValueError):
        resample_spatial(jnp.zeros((1, 16, 1)), (8,), periodic=True, method="fourier")


def test_interp_names():
    assert paper_eval.split_interp("linear") == ("linear", "linear")
    assert paper_eval.split_interp("fourier+cubic2") == ("fourier", "cubic2")


def test_the_cubic_spline_accepts_complex_values():
    t = jnp.linspace(0, 1, 33)
    q = jnp.linspace(0, 1, 257)
    out = interpax.interp1d(q, t, jnp.exp(4j * t)[:, None], method="cubic2")
    np.testing.assert_allclose(out[:, 0], jnp.exp(4j * q), atol=1e-5)
