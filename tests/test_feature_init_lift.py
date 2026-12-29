import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from gukno.networks.autoencoders.glow import FeatureInitLift


def _field(n, complex_valued, batch=3, seed=0):
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rng = np.random.default_rng(seed)
    out = 0
    for m in range(1, 5):
        amp = rng.normal(size=(batch, 1)) / m
        phase = rng.uniform(0, 2 * np.pi, size=(batch, 1))
        out = out + amp * np.cos(m * x[None] + phase)
    if complex_valued:
        out = out + 1j * rng.normal(size=(batch, 1)) * np.sin(x[None])
        return jnp.asarray(out[..., None], dtype=jnp.complex64)
    return jnp.asarray(out[..., None], dtype=jnp.float32)


def _lift(n=64, d_out=24, complex_valued=False, **kwargs):
    dtype = jnp.complex64 if complex_valued else jnp.float32
    return FeatureInitLift(
        1, d_out, resolution=(n,), rngs=nnx.Rngs(0), param_dtype=dtype, **kwargs
    )


def test_decoder_is_an_exact_left_inverse():
    for complex_valued in (False, True):
        lift = _lift(complex_valued=complex_valued)
        u = _field(64, complex_valued)
        z = lift.encode(u)
        assert z.shape == (3, 64, 24)
        np.testing.assert_array_equal(np.asarray(lift.decode(z)), np.asarray(u))
        # The decoder ignores whatever the feature channels contain.
        z = z.at[..., 1:].set(123.0)
        np.testing.assert_array_equal(np.asarray(lift.decode(z)), np.asarray(u))


def test_first_feature_channels_start_as_derivatives_and_products():
    n = 64
    lift = _lift(n=n, modes=16, noise=0.0)
    u = _field(n, False)
    z = lift.encode(u)
    freq = np.fft.fftfreq(n, 1.0 / n)
    spectrum = np.fft.fft(np.asarray(u[..., 0]), axis=-1)
    for order, channel in ((1, 1), (2, 2), (3, 3)):
        expected = np.fft.ifft(spectrum * (1j * freq / 16) ** order, axis=-1).real
        np.testing.assert_allclose(
            np.asarray(z[..., channel]), expected, atol=1e-4, rtol=1e-4
        )
    np.testing.assert_allclose(
        np.asarray(z[..., 4]), np.asarray(u[..., 0]) ** 2, atol=1e-5, rtol=1e-5
    )


def test_features_are_trainable_and_gradients_are_finite():
    lift = _lift(complex_valued=True)
    u = _field(64, True)

    def loss(model):
        return jnp.mean(jnp.abs(model.encode(u)) ** 2)

    grads = nnx.grad(loss)(lift)
    leaves = jax.tree_util.tree_leaves(nnx.state(grads, nnx.Param))
    assert leaves and all(bool(jnp.isfinite(leaf).all()) for leaf in leaves)
    assert any(float(jnp.abs(leaf).max()) > 0 for leaf in leaves)


def test_pointwise_gram_starts_above_rank_one():
    lift = _lift(modes=8)
    u = _field(64, False, batch=16)
    z = np.asarray(lift.encode(u))
    flat = z.reshape(-1, z.shape[-1])
    # Compare the feature channels after per-channel standardization.
    flat = (flat - flat.mean(0)) / (flat.std(0) + 1e-12)
    eig = np.linalg.eigvalsh(flat.T @ flat / flat.shape[0])
    assert eig.sum() ** 2 / (eig**2).sum() > 3.0


def test_two_dimensional_field_round_trips():
    lift = FeatureInitLift(
        1, 12, resolution=(16, 16), rngs=nnx.Rngs(1), param_dtype=jnp.float32, modes=4
    )
    u = jax.random.normal(jax.random.PRNGKey(0), (2, 16, 16, 1))
    z = lift.encode(u)
    assert z.shape == (2, 16, 16, 12)
    np.testing.assert_array_equal(np.asarray(lift.decode(z)), np.asarray(u))
