from __future__ import annotations

import os
import unittest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from flax import nnx
import jax.numpy as jnp

from gukno.networks.autoencoders.fno_autoencoder import (
    FNOAutoencoder as FunctionalAutoencoder,
)
from gukno.networks.autoencoders.injective import ZeroPadTruncate
from gukno.networks.autoencoders.glow import (
    GlowAutoencoder,
    StiefelChannelMixing,
    UnconstrainedInjectiveLift,
)


class FunctionalAutoencoderContractTest(unittest.TestCase):
    def test_fno_encoder_outputs_one_channel_per_koopman_dimension(self):
        latent_dim = 6
        model = FunctionalAutoencoder(
            spatial_dims=1,
            channels=1,
            latent_dim=latent_dim,
            complex_latent=True,
            encoder_args={
                "hidden_dim": 8,
                "modes": 4,
                "num_layers": 1,
                "norm": None,
            },
            decoder_args={
                "hidden_dim": 8,
                "modes": 4,
                "num_layers": 1,
                "norm": None,
            },
            positional_encoding_args={"num_frequencies": 2},
            functional_args={"num_frequencies": 2},
            rngs=nnx.Rngs(params=0, dropout=1),
        )
        u = jnp.ones((2, 8, 1), dtype=jnp.float32)

        encoder_features = model.fno_encoder(model.pos_emb(u))
        latent = model.encode(u)

        self.assertEqual(encoder_features.shape, (2, 8, latent_dim))
        self.assertEqual(latent.shape, (2, 8, latent_dim))


class GlowAutoencoderContractTest(unittest.TestCase):
    def _model(
        self,
        *,
        complex_valued: bool,
        complex_latent: bool,
        convert_complex_to_real: bool = False,
        channel_lift: str | None = "zero_pad",
        channel_mixing: str = "lu",
        stiefel_method: str = "cayley",
        injective_trainable: bool = False,
    ):
        kwargs = {}
        if channel_lift is not None:
            kwargs["channel_lift"] = channel_lift
        return GlowAutoencoder(
            spatial_dims=1,
            channels=1,
            latent_dim=4,
            complex_valued=complex_valued,
            complex_latent=complex_latent,
            convert_complex_to_real=convert_complex_to_real,
            encoder_args={
                "hidden_dim": 4,
                "modes": 4,
                "num_layers": 1,
                "norm": None,
            },
            resolution=(8,),
            num_layers=1,
            coupling_type="additive",
            channel_mixing=channel_mixing,
            stiefel_method=stiefel_method,
            injective_trainable=injective_trainable,
            injective_hidden_dim=2,
            rngs=nnx.Rngs(params=0, dropout=1),
            **kwargs,
        )

    def test_real_pde_with_complex_latent_uses_native_complex_flow(self):
        model = self._model(complex_valued=False, complex_latent=True)
        u = jnp.linspace(-1.0, 1.0, 16, dtype=jnp.float32).reshape(2, 8, 1)

        latent = model.encode(u)
        decoded = model.decode(latent * (1.0 + 0.1j))

        self.assertTrue(jnp.issubdtype(latent.dtype, jnp.complexfloating))
        self.assertFalse(jnp.issubdtype(decoded.dtype, jnp.complexfloating))
        self.assertEqual(decoded.shape, u.shape)

    def test_complex_pde_with_real_latent_uses_real_boundary_channels(self):
        model = self._model(
            complex_valued=True,
            complex_latent=False,
            convert_complex_to_real=True,
        )
        real = jnp.linspace(-1.0, 1.0, 16, dtype=jnp.float32).reshape(2, 8, 1)
        u = real + 1j * (0.5 - real)

        latent = model.encode(u)
        decoded = model.decode(latent)

        self.assertFalse(jnp.issubdtype(latent.dtype, jnp.complexfloating))
        self.assertTrue(jnp.issubdtype(decoded.dtype, jnp.complexfloating))
        self.assertLess(float(jnp.max(jnp.abs(decoded - u))), 1e-3)

    def test_zero_padding_is_the_default_channel_lift(self):
        model = self._model(
            complex_valued=False,
            complex_latent=False,
            channel_lift=None,
        )

        self.assertIsInstance(model.flow.lift_project, ZeroPadTruncate)

    def test_real_learnable_unitary_channel_mixing_is_orthogonal(self):
        model = self._model(
            complex_valued=False,
            complex_latent=False,
            channel_mixing="unitary_learnable",
            stiefel_method="pogo",
        )
        mixer = model.flow.blocks[0].channel_mixing
        self.assertIsInstance(mixer, StiefelChannelMixing)
        matrix = mixer.matrix
        identity = jnp.eye(matrix.shape[0], dtype=matrix.dtype)

        self.assertFalse(jnp.issubdtype(matrix.dtype, jnp.complexfloating))
        self.assertLess(
            float(jnp.max(jnp.abs(matrix.T @ matrix - identity))),
            1e-4,
        )

    def test_exact_injective_lifts_reconstruct_real_and_complex_inputs(self):
        for complex_latent in (False, True):
            for channel_lift in ("injective", "injective_two_layer"):
                with self.subTest(
                    complex_latent=complex_latent,
                    channel_lift=channel_lift,
                ):
                    model = self._model(
                        complex_valued=False,
                        complex_latent=complex_latent,
                        channel_lift=channel_lift,
                        injective_trainable=True,
                    )
                    u = jnp.linspace(
                        -1.0,
                        1.0,
                        16,
                        dtype=jnp.float32,
                    ).reshape(2, 8, 1)
                    decoded = model.decode(model.encode(u))
                    self.assertLess(
                        float(jnp.max(jnp.abs(decoded - u))),
                        2e-3,
                    )

    def test_unconstrained_lift_has_exact_initial_left_inverse(self):
        model = self._model(
            complex_valued=False,
            complex_latent=True,
            channel_lift="unconstrained",
        )
        lift = model.flow.lift_project
        self.assertIsInstance(lift, UnconstrainedInjectiveLift)
        self.assertLess(float(lift.left_inverse_loss()), 1e-7)
        u = jnp.linspace(-1.0, 1.0, 16).reshape(2, 8, 1)
        self.assertLess(
            float(jnp.max(jnp.abs(model.decode(model.encode(u)) - u))),
            2e-3,
        )

        lift.projector_matrix.value = (
            0.5 * lift.projector_matrix.value
        )
        self.assertGreater(float(lift.left_inverse_loss()), 1e-3)


if __name__ == "__main__":
    unittest.main()
