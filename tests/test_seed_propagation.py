from __future__ import annotations

import numpy as np
from flax import nnx

from gukno.networks.positional_encoding import PositionalEncoding
from gukno.utils.rational_quadratic_spline import RationalQuadraticSpline


def test_rational_quadratic_spline_uses_supplied_rng():
    first = RationalQuadraticSpline(rngs=nnx.Rngs(params=11))
    repeated = RationalQuadraticSpline(rngs=nnx.Rngs(params=11))
    different = RationalQuadraticSpline(rngs=nnx.Rngs(params=12))

    np.testing.assert_array_equal(first.theta[...], repeated.theta[...])
    assert not np.array_equal(first.theta[...], different.theta[...])


def test_positional_encoding_uses_supplied_rng():
    kwargs = {
        "dims": 1,
        "random_fourier_features": True,
        "num_fourier_features": 4,
    }
    first = PositionalEncoding(**kwargs, rngs=nnx.Rngs(21))
    repeated = PositionalEncoding(**kwargs, rngs=nnx.Rngs(21))
    different = PositionalEncoding(**kwargs, rngs=nnx.Rngs(22))

    np.testing.assert_array_equal(first.B[...], repeated.B[...])
    assert not np.array_equal(first.B[...], different.B[...])
