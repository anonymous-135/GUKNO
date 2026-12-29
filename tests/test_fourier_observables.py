import jax
import jax.numpy as jnp
from flax import nnx
import numpy as np
import pytest

from configs.gukno import get_config
from examples.utils.model_factories import get_model_factory
from examples.utils.model_io import save_model_export, load_model_export
from examples.utils.problem_specs import get_problem_spec
from gukno.networks.autoencoders.fourier_frame import FourierFrame
from gukno.loss_fns.loss_fns_gukno import loss_fn_gukno


@pytest.mark.parametrize('signed,n', [(True, 17), (True, 32), (False, 24)])
def test_frame_isometry_and_adjoint(signed, n):
    frame = FourierFrame(2, 20, bands=8, signed=signed)
    dtype = jnp.complex64 if signed else jnp.float32
    x = jax.random.normal(jax.random.key(0), (2, 3, n, 2), dtype)
    y = jax.random.normal(jax.random.key(1), (2, 3, n, 20), dtype)
    ax = frame.encode(x)
    np.testing.assert_allclose(frame.decode(ax), x, atol=2e-6)
    np.testing.assert_allclose(jnp.linalg.norm(ax), jnp.linalg.norm(x), rtol=2e-6)
    np.testing.assert_allclose(jnp.vdot(ax, y), jnp.vdot(x, frame.decode(y)), atol=5e-5)


def test_signed_modes_in_distinct_bands():
    f = FourierFrame(1, 12, bands=8, signed=True)
    x = jnp.exp(2j * jnp.pi * 3 * jnp.arange(16) / 16)[:, None]
    for v, c in ((x, 1), (x.conj(), 5)):
        np.testing.assert_allclose(f.encode(v)[..., c:c+1], v, atol=1e-6)


@pytest.mark.parametrize('problem,lift,coupling', [
    ('kdv', 'fourier_graph', 'additive'), ('nls', 'fourier_frame', 'cross_band_additive'),
])
def test_factory_roundtrip_gradients_and_export(tmp_path, problem, lift, coupling):
    c = get_config()
    c.arch.koopman_dim = c.arch.hidden_dim = 12
    c.arch.modes = 4
    ae = c.arch.autoencoder_args
    ae.channel_lift, ae.coupling_type = lift, coupling
    ae.num_layers = 0 if lift == 'fourier_graph' else 1
    ae.cross_band_width = 2
    spec = get_problem_spec(problem)
    model = get_model_factory('gukno')(spec, c.arch, rngs=nnx.Rngs(params=0, dropout=1))
    x = jax.random.normal(jax.random.key(4), (2, 64, 1),
                          jnp.float32 if problem == 'kdv' else jnp.complex64)
    z = model.encode(x)
    np.testing.assert_allclose(model.decode(z), x, atol=3e-5)
    # A nontrivial probe: reconstruction itself should have zero parameter gradient.
    probe = jax.random.normal(jax.random.key(5), z.shape, z.dtype)
    grads = nnx.grad(lambda m: jnp.vdot(probe, m.encode(x)).real)(model.autoencoder)
    mod = grads.flow.lift_project.network if lift == 'fourier_graph' else grads.flow.blocks[0].coupling.network.output
    leaves = jax.tree.leaves(nnx.state(mod, nnx.Param))
    assert all(jnp.all(jnp.isfinite(g)) for g in leaves) and max(jnp.max(abs(g)) for g in leaves) > 0
    path = save_model_export(model, tmp_path / f'gukno_{problem}_frame',
                             model_name='gukno', problem=problem, config=c)
    restored = load_model_export(path)
    np.testing.assert_allclose(restored.encode(x), z, atol=2e-6)


def test_motion_loss_persistence_and_horizon_selection():
    class Model:
        latent_state_kind = 'function'

        def encode(self, x):
            return 3j * x

        def rollout_with_latent(self, x, **kwargs):
            pred = jnp.repeat(x[:, None], 8, axis=1)
            # Exact latent prediction at h=1, persistence elsewhere.
            return pred, self.encode(pred.at[:, 0].add(1))

    c = get_config()
    c.dataloader.num_steps = 8
    c.loss_fn.latent_motion_horizons = '1,8'
    x = jnp.ones((2, 5, 1)); y = x[:, None] + jnp.arange(1, 9)[None, :, None, None]
    fn = loss_fn_gukno(c)
    m = Model()
    _, (_, logs) = fn(m, (x, y), dict(c.loss_fn.weights), m)
    assert logs['physical_prediction_loss_path_8'] == pytest.approx(np.mean(np.arange(1, 9)**2))
    ref = (1+64)/2
    assert logs['latent_motion_reference_mse'] == pytest.approx(ref)
    assert logs['koopman_prediction_loss_path_8'] == pytest.approx(ref / 2)
    # Constant trajectory must not trigger a divide by zero.
    assert jnp.isfinite(fn(m, (x, jnp.broadcast_to(x[:, None], y.shape)), dict(c.loss_fn.weights), m)[0])


def test_phase_metric_measures_phase_not_amplitude():
    from examples.utils.evaluation import _phase_band_sums

    y = jax.random.normal(jax.random.key(7), (3, 8, 32, 1), jnp.complex64)
    num, den = _phase_band_sums(2j * y, y, bands=8)
    np.testing.assert_allclose(jnp.sqrt(num / den), np.pi / 2, rtol=1e-5)
