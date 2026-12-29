from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from baselines.eno import ENO
from baselines.hnko import HNKO
from gukno.utils.resample import resample_spatial


def _periodic_field(*shape, complex_valued=False):
    grid = np.meshgrid(
        *[np.arange(n) / n for n in shape], indexing="ij"
    )
    values = sum(np.sin(2 * np.pi * (x + 0.1 * i)) for i, x in enumerate(grid))
    if complex_valued:
        values = values + 1j * np.roll(values, 1, axis=0)
        return jnp.asarray(values, jnp.complex64)[None, ..., None]
    return jnp.asarray(values, jnp.float32)[None, ..., None]


@pytest.mark.parametrize("shape", [(64,), (32, 48)])
def test_periodic_downsampling_by_an_integer_factor_picks_the_grid_points(shape):
    fine = _periodic_field(*(4 * n for n in shape))

    coarse = resample_spatial(fine, shape, periodic=True)

    index = (0, *(slice(None, None, 4) for _ in shape), 0)
    np.testing.assert_allclose(coarse[0, ..., 0], fine[index], atol=1e-6)


@pytest.mark.parametrize("complex_valued", [False, True])
@pytest.mark.parametrize("shape", [(256,), (96, 128)])
def test_periodic_upsampling_wraps_around(shape, complex_valued):
    coarse_shape = tuple(n // 4 for n in shape)
    coarse = _periodic_field(*coarse_shape, complex_valued=complex_valued)

    fine = resample_spatial(coarse, shape, periodic=True)

    assert fine.shape == (1, *shape, 1)
    assert fine.dtype == coarse.dtype
    # The coarse points are retained.
    index = (0, *(slice(None, None, 4) for _ in shape), 0)
    np.testing.assert_allclose(fine[index], coarse[0, ..., 0], atol=1e-6)
    # Past the last coarse point, the field interpolates towards the first.
    last = fine[(0, -2, *([0] * (len(shape) - 1)), 0)]
    other = (0,) * (len(shape) - 1)
    expected = 0.5 * (coarse[(0, -1, *other, 0)] + coarse[(0, 0, *other, 0)])
    np.testing.assert_allclose(last, expected, atol=1e-6)


def test_non_periodic_grids_keep_both_ends():
    u = jnp.linspace(2.0, 5.0, 5)[None, :, None]

    out = resample_spatial(u, (13,), periodic=False)

    np.testing.assert_allclose(out[0, :, 0], np.linspace(2.0, 5.0, 13), rtol=1e-6)


def test_mismatched_dimensions_are_rejected():
    with pytest.raises(ValueError):
        resample_spatial(jnp.zeros((1, 4, 1)), (8, 8), periodic=True)


@pytest.mark.parametrize("periodic", [True, False])
def test_baselines_use_their_own_boundary_condition(periodic):
    u = _periodic_field(16)
    expected = resample_spatial(u, (40,), periodic=periodic)

    class Settings:
        pass

    settings = Settings()
    settings.periodic = periodic

    np.testing.assert_array_equal(
        HNKO._resample_spatial(settings, u, (40,)), expected
    )
    np.testing.assert_array_equal(
        ENO._resample_spatial(settings, u, (40,)), expected
    )
