import os
import unittest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from flax import nnx
import jax
import jax.numpy as jnp

from gukno.networks.autoencoders.glow import (
    GlowAutoencoder,
    StiefelChannelMixing,
)
from gukno.matrices.fixed_channel_mixing import FixedChannelMixing


def _complex_input():
    real = jnp.linspace(-1.0, 1.0, 16, dtype=jnp.float32).reshape(2, 8, 1)
    imag = jnp.linspace(0.5, -0.5, 16, dtype=jnp.float32).reshape(2, 8, 1)
    return real + 1j * imag


def _autoencoder(
    *,
    coupling_type,
    convert_complex_to_real=False,
    complex_latent=True,
    channel_mixing="lu",
    stiefel_method="cayley",
    resolution=(8,),
    additive_shift_clamp=0.0,
    remat_coupling_network=False,
):
    return GlowAutoencoder(
        spatial_dims=1,
        channels=1,
        latent_dim=4,
        complex_valued=True,
        convert_complex_to_real=convert_complex_to_real,
        complex_latent=complex_latent,
        encoder_args={
            "hidden_dim": 4,
            "modes": 4,
            "num_layers": 1,
            "norm": None,
        },
        resolution=resolution,
        num_layers=1,
        channel_lift="zero_pad",
        coupling_type=coupling_type,
        additive_shift_clamp=additive_shift_clamp,
        remat_coupling_network=remat_coupling_network,
        channel_mixing=channel_mixing,
        stiefel_method=stiefel_method,
        rngs=nnx.Rngs(params=0, dropout=1),
    )


class ComplexGlowTest(unittest.TestCase):
    def test_coupling_rematerialization_is_opt_in_and_preserves_autodiff(self):
        default = _autoencoder(coupling_type="affine")
        rematerialized = _autoencoder(
            coupling_type="affine",
            remat_coupling_network=True,
        )
        x = _complex_input()

        self.assertFalse(default.flow.blocks[0].coupling.rematerialize_network)
        encoded_default = default.encode(x)
        encoded_rematerialized = rematerialized.encode(x)
        gradient_default = jax.grad(
            lambda value: jnp.mean(jnp.abs(default.encode(value)) ** 2)
        )(x)
        gradient_rematerialized = jax.grad(
            lambda value: jnp.mean(
                jnp.abs(rematerialized.encode(value)) ** 2
            )
        )(x)

        self.assertEqual(
            float(jnp.max(jnp.abs(encoded_default - encoded_rematerialized))),
            0.0,
        )
        self.assertEqual(
            float(jnp.max(jnp.abs(gradient_default - gradient_rematerialized))),
            0.0,
        )

    def test_native_complex_additive_roundtrip(self):
        model = _autoencoder(coupling_type="additive")
        x = _complex_input()

        z = model.encode(x)
        y = model.decode(z)

        self.assertTrue(jnp.issubdtype(z.dtype, jnp.complexfloating))
        self.assertEqual(z.shape, (2, 8, 4))
        self.assertTrue(jnp.issubdtype(y.dtype, jnp.complexfloating))
        self.assertEqual(y.shape, x.shape)
        self.assertLess(float(jnp.max(jnp.abs(y - x))), 1e-3)

    def test_additive_shift_clamp_bounds_complex_shift_and_preserves_inverse(self):
        clamp = 0.1
        model = _autoencoder(
            coupling_type="additive",
            additive_shift_clamp=clamp,
        )
        coupling = model.flow.blocks[0].coupling
        coupling.network.projection.bias.value = jnp.full_like(
            coupling.network.projection.bias.value,
            100.0 + 100.0j,
        )
        x = _complex_input()
        lifted = model.flow.lift_project.encode(x)
        z1, _ = coupling.split(lifted)

        shift = coupling._shift(z1)
        encoded = model.encode(x)
        decoded = model.decode(encoded)

        self.assertLessEqual(float(jnp.max(jnp.abs(shift))), clamp + 1e-6)
        self.assertLess(float(jnp.max(jnp.abs(decoded - x))), 1e-3)

    def test_additive_shift_clamp_is_finite_at_zero_after_underflow(self):
        # GPU arithmetic flushes subnormal float32 values to zero.  An extreme
        # clamp reproduces that same numerical edge case on CPU and guards the
        # zero-initialized coupling used by every real training run.
        model = _autoencoder(
            coupling_type="additive",
            additive_shift_clamp=1e38,
        )
        coupling = model.flow.blocks[0].coupling
        x = _complex_input()
        lifted = model.flow.lift_project.encode(x)
        z1, _ = coupling.split(lifted)

        shift = coupling._shift(z1)

        self.assertTrue(bool(jnp.all(jnp.isfinite(shift))))

    def test_native_complex_affine_ldj_and_nll(self):
        model = _autoencoder(coupling_type="affine")
        x = _complex_input()

        z, ldj = model.encode_and_ldj(x)
        y = model.decode(z)
        nll = model.nll(z, ldj)

        self.assertTrue(jnp.issubdtype(z.dtype, jnp.complexfloating))
        self.assertFalse(jnp.issubdtype(ldj.dtype, jnp.complexfloating))
        self.assertEqual(ldj.shape, (2,))
        self.assertTrue(jnp.isfinite(nll))
        self.assertLess(float(jnp.max(jnp.abs(y - x))), 1e-3)

    def test_flow_has_no_resolution_sized_base_distribution_state(self):
        small = _autoencoder(coupling_type="affine", resolution=(8,))
        large = _autoencoder(coupling_type="affine", resolution=(32,))

        self.assertFalse(hasattr(small.flow, "mean"))
        self.assertFalse(hasattr(small.flow, "cov"))

        def state_numel(model):
            return sum(
                leaf.size
                for leaf in jax.tree.leaves(nnx.state(model))
                if hasattr(leaf, "size")
            )

        self.assertEqual(state_numel(small), state_numel(large))

    def test_complex_to_real_uses_a_real_latent_and_complex_physical_boundary(self):
        model = _autoencoder(
            coupling_type="additive",
            convert_complex_to_real=True,
            complex_latent=False,
        )
        x = _complex_input()

        z = model.encode(x)
        y = model.decode(z)

        self.assertFalse(jnp.issubdtype(z.dtype, jnp.complexfloating))
        self.assertEqual(z.shape, (2, 8, 4))
        self.assertTrue(jnp.issubdtype(y.dtype, jnp.complexfloating))
        self.assertEqual(y.shape, x.shape)
        self.assertLess(float(jnp.max(jnp.abs(y - x))), 1e-3)

    def test_native_complex_learnable_unitary_mixers_are_invertible(self):
        x = _complex_input()
        for method in ("exp", "cayley", "pogo", "muon"):
            with self.subTest(method=method):
                model = _autoencoder(
                    coupling_type="additive",
                    channel_mixing="unitary_learnable",
                    stiefel_method=method,
                )
                mixer = model.flow.blocks[0].channel_mixing
                self.assertIsInstance(mixer, StiefelChannelMixing)

                matrix = mixer.matrix
                identity = jnp.eye(matrix.shape[0], dtype=matrix.dtype)
                self.assertLess(
                    float(jnp.max(jnp.abs(matrix.conj().T @ matrix - identity))),
                    1e-4,
                )

                z, ldj = model.encode_and_ldj(x)
                y = model.decode(z)
                self.assertLess(float(jnp.max(jnp.abs(y - x))), 1e-3)
                self.assertLess(float(jnp.max(jnp.abs(ldj))), 1e-6)

    def test_fixed_unitary_mixer_is_unitary_and_has_no_parameters(self):
        model = _autoencoder(
            coupling_type="additive",
            channel_mixing="unitary",
        )
        mixer = model.flow.blocks[0].channel_mixing
        matrix = mixer.matrix
        identity = jnp.eye(matrix.shape[0], dtype=matrix.dtype)

        self.assertIsInstance(mixer, FixedChannelMixing)
        self.assertEqual(len(nnx.state(mixer, nnx.Param)), 0)
        self.assertLess(
            float(jnp.max(jnp.abs(matrix.conj().T @ matrix - identity))),
            1e-4,
        )


if __name__ == "__main__":
    unittest.main()
