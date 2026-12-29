from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from configs.gukno import get_config
from examples.utils.model_factories import create_gukno
from examples.utils.problem_specs import get_problem_spec
from gukno.networks.autoencoders.fourier_frame import (
    CrossBandConditioner, fourier_band_index, fourier_shell_index)


@pytest.mark.parametrize("n", (17, 32, 64))
@pytest.mark.parametrize(("bands", "signed"), ((8, True), (4, False), (6, True)))
def test_shells_reduce_to_the_1d_bands(n, bands, signed):
    np.testing.assert_array_equal(fourier_shell_index((n,), bands, signed),
                                  fourier_band_index(n, bands, signed))


def test_2d_shells_are_radial_and_signed_by_half_space():
    index = np.asarray(fourier_shell_index((16, 16), 8, True))
    # |k| = 5 lies in shell 2 (4 <= |k| < 8) for (3, 4), (4, 3), (0, 5).
    assert index[3, 4] == index[4, 3] == index[0, 5] == 2
    # The opposite wavevector is in the matching negative band.
    assert index[-3, -4] == index[0, -5] == index[-3, 4] == 2 + 4
    assert index[0, 0] == 0 and index[1, 0] == 0
    unsigned = np.asarray(fourier_shell_index((16, 16), 4, False))
    np.testing.assert_array_equal(unsigned, np.minimum(index % 4, 3))


def test_gated_encoder_runs_and_inverts_in_2d():
    c = get_config()
    c.arch.koopman_dim = c.arch.hidden_dim = 12
    c.arch.modes = 4
    ae = c.arch.autoencoder_args
    ae.channel_lift = "zero_pad"
    ae.num_layers = 2
    ae.coupling_type = "cross_band_additive"
    ae.cross_band_width = 3
    m = create_gukno(get_problem_spec("zk"), c.arch, rngs=nnx.Rngs(params=0, dropout=1))
    x = 0.1 * jax.random.normal(jax.random.key(3), (2, 16, 16, 1), jnp.float32)
    z = m.encode(x)
    np.testing.assert_allclose(m.decode(z), x, atol=3e-6)
    # The gate is not a no-op: removing it changes the encoding.
    gates = [node for _, node in nnx.iter_graph(m) if isinstance(node, CrossBandConditioner)]
    assert len(gates) == 2
    for gate in gates:
        gate.output.kernel.value *= 0
    assert float(jnp.max(jnp.abs(m.encode(x) - z))) > 1e-6


def test_gated_gukno_trains_in_3d():
    """No 3D problem exists yet; a 3D copy of the ZK spec checks the whole model."""
    import dataclasses

    from gukno.training.gram_calibration import _pointwise_second_moments

    spec = dataclasses.replace(get_problem_spec("zk"), spatial_dims=3, domain=(20.0,) * 3,
                               train_spatial_discretization=(8, 8, 8))
    c = get_config()
    c.arch.koopman_dim = c.arch.hidden_dim = 12
    c.arch.modes = 4
    ae = c.arch.autoencoder_args
    ae.num_layers = 2
    ae.coupling_type = "cross_band_additive"
    ae.cross_band_width = 3
    m = create_gukno(spec, c.arch, rngs=nnx.Rngs(params=0, dropout=1))
    x = 0.1 * jax.random.normal(jax.random.key(3), (2, 8, 8, 8, 1), jnp.float32)
    z = m.encode(x)
    assert z.shape == (2, 8, 8, 8, 12)
    np.testing.assert_allclose(m.decode(z), x, atol=3e-6)
    prediction, _ = m.rollout_with_latent(x, rollout_schedule=(2, 2))
    assert prediction.shape == (2, 4, 8, 8, 8, 1) and bool(jnp.all(jnp.isfinite(prediction)))
    grads = nnx.grad(lambda model: jnp.mean(jnp.abs(
        model.rollout_with_latent(x, rollout_schedule=(2, 2))[0]) ** 2))(m)
    leaves = jax.tree.leaves(grads)
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in leaves)
    assert max(float(jnp.max(jnp.abs(v))) for v in leaves) > 1e-6
    _, moments = _pointwise_second_moments(m, x)
    assert np.asarray(moments).shape == (2, 12, 12)
