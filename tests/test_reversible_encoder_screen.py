from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from configs.gukno import get_config
from examples.utils.model_factories import create_gukno
from examples.utils.model_io import load_model_export, save_model_export
from examples.utils.problem_specs import get_problem_spec
from gukno.networks.autoencoders.fourier_frame import FourierFrame
from gukno.networks.autoencoders.reversible_spectral import LearnedFourierFrame


@pytest.mark.parametrize(
    "n,dtype", [(17, jnp.complex64), (32, jnp.complex64), (18, jnp.float32)]
)
def test_learned_frame_isometric_after_parameter_change(n, dtype):
    f = LearnedFourierFrame(2, 21, bands=8, param_dtype=dtype)
    fixed = FourierFrame(2, 21, bands=8, signed=dtype == jnp.complex64)
    x = jax.random.normal(jax.random.key(1), (2, 3, n, 2), dtype)
    y = jax.random.normal(jax.random.key(2), (2, 3, n, 21), dtype)
    np.testing.assert_allclose(f.encode(x), fixed.encode(x), atol=2e-6)
    f.tangent[...] = jax.random.normal(jax.random.key(3), f.tangent[...].shape, dtype)
    ax = f.encode(x)
    np.testing.assert_allclose(f.decode(ax), x, atol=2e-6)
    np.testing.assert_allclose(jnp.vdot(ax, y), jnp.vdot(x, f.decode(y)), atol=2e-5)
    np.testing.assert_allclose(jnp.linalg.norm(ax), jnp.linalg.norm(x), rtol=2e-6)


@pytest.mark.parametrize(
    "problem,lift,coupling",
    [
        ("kdv", "learned_fourier_frame", "additive"),
        ("nls", "learned_fourier_frame", "cross_band_additive"),
        ("nls", "fourier_frame", "pointwise_additive"),
    ],
)
def test_encoder_factory_gradient_and_export(
    tmp_path, problem, lift, coupling
):
    c = get_config()
    c.arch.koopman_dim = c.arch.hidden_dim = 12
    c.arch.modes = 4
    ae = c.arch.autoencoder_args
    ae.channel_lift = lift
    ae.num_layers = 2
    ae.coupling_type = coupling
    ae.cross_band_width = 3
    m = create_gukno(
        get_problem_spec(problem), c.arch, rngs=nnx.Rngs(params=0, dropout=1)
    )
    x = 0.1 * jax.random.normal(
        jax.random.key(3),
        (2, 64, 1),
        jnp.float32 if problem == "kdv" else jnp.complex64,
    )
    z = m.encode(x)
    np.testing.assert_allclose(m.decode(z), x, atol=3e-6)
    probe = jax.random.normal(jax.random.key(2), z.shape, z.dtype)
    g = nnx.grad(lambda a: jnp.vdot(probe, a.encode(x)).real)(m.autoencoder)
    leaves = jax.tree.leaves(g)
    assert all(jnp.all(jnp.isfinite(v)) for v in leaves)
    assert max(float(jnp.max(abs(v))) for v in leaves) > 1e-6
    path = save_model_export(
        m, tmp_path / "model", problem=problem, model_name="gukno", config=c
    )
    restored = load_model_export(path)
    np.testing.assert_allclose(restored.encode(x), z, atol=3e-6)
