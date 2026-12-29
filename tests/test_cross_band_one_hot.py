"""The cross-band conditioner's one-hot band lookup matches indexing."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from gukno.networks.autoencoders.fourier_frame import (
    CrossBandConditioner,
    fourier_shell_index,
)


class _Zero(nnx.Module):
    def __call__(self, x):
        return jnp.zeros_like(x)


def _indexed(conditioner, x, table):
    """The former formulation: ``response[shell_index]``."""
    p = conditioner.analysis(x / conditioner.input_rms)
    axes = tuple(range(-conditioner.spatial_dims - 1, -1))
    shape = tuple(p.shape[a] for a in axes)
    response = table[fourier_shell_index(shape, conditioner.bands, conditioner.signed)]
    h = jnp.fft.ifftn(jnp.fft.fftn(p, axes=axes) * response, axes=axes)
    if not conditioner.signed:
        h = h.real
    signal, gate = jnp.split(h, 2, axis=-1)
    power = jnp.abs(gate) ** 2
    return conditioner.input_rms * conditioner.output(signal * (power / (1 + power)))


@pytest.mark.parametrize("spatial_shape", [(32,), (16, 16)])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.complex64])
def test_one_hot_lookup_matches_indexing(spatial_shape, dtype):
    channels = 6
    conditioner = CrossBandConditioner(
        _Zero(), channels, bands=4, width=3, input_rms=0.5, param_dtype=dtype,
        rngs=nnx.Rngs(0), spatial_dims=len(spatial_shape),
    )
    x = jax.random.normal(jax.random.key(1), (2, *spatial_shape, channels), dtype)
    table = conditioner.response.value
    np.testing.assert_allclose(conditioner(x), _indexed(conditioner, x, table), rtol=1e-6, atol=1e-7)

    cotangent = jax.random.normal(jax.random.key(2), x.shape, dtype)

    new = nnx.grad(lambda m: jnp.real(jnp.vdot(cotangent, m(x))))(conditioner)

    def old_loss(t):
        return jnp.real(jnp.vdot(cotangent, _indexed(conditioner, x, t)))

    np.testing.assert_allclose(
        new["response"].value, jax.grad(old_loss)(table), rtol=1e-5, atol=1e-6
    )
