from __future__ import annotations

import os
import unittest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from flax import nnx
import jax.numpy as jnp

from gukno.networks.gukno import GUKNO


def _model(refresh_mode: str | None = None):
    kwargs = {}
    if refresh_mode is not None:
        kwargs["eigval_refresh_mode"] = refresh_mode
        # Keep the refresh-mode comparison phase-sensitive so recomputation
        # at a block boundary has an observable effect.
        kwargs["eigval_context_mode"] = "full"
    return GUKNO(
        koopman_dim=4,
        spatial_dims=1,
        channels=1,
        rank=1.0,
        koopman_matrix="unitary_factorized",
        complex_valued=False,
        autoencoder_type="fno",
        rollout_type="latent",
        encoder_args={
            "hidden_dim": 4,
            "modes": 2,
            "num_layers": 1,
            "norm": None,
        },
        decoder_args={
            "hidden_dim": 4,
            "modes": 2,
            "num_layers": 1,
            "norm": None,
        },
        autoencoder_args={
            "positional_encoding_args": {"num_frequencies": 1},
            "functional_args": {"num_frequencies": 1},
        },
        eigval_network=True,
        gram_matrix=False,
        rngs=nnx.Rngs(params=0, dropout=1),
        **kwargs,
    )


class EigenvalueRefreshTest(unittest.TestCase):
    def test_trajectory_invariant_spectrum_is_the_default(self):
        model = _model()

        self.assertEqual(model.eigval_refresh_mode, "trajectory")
        self.assertEqual(model.eigval_context_mode, "invariants")

    def test_trajectory_context_is_independent_of_latent_block_size(self):
        model = _model("trajectory")
        u = jnp.linspace(-1.0, 1.0, 16, dtype=jnp.float32).reshape(2, 8, 1)

        every_step = model(
            u,
            koopman_steps=1,
            repeat_steps=4,
            dt=1000.0,
            rollout_type="latent",
        )
        one_block = model(
            u,
            koopman_steps=4,
            repeat_steps=1,
            dt=1000.0,
            rollout_type="latent",
        )

        self.assertLess(float(jnp.max(jnp.abs(every_step - one_block))), 1e-6)

    def test_rollout_context_refreshes_at_latent_block_boundaries(self):
        model = _model("rollout")
        u = jnp.linspace(-1.0, 1.0, 16, dtype=jnp.float32).reshape(2, 8, 1)

        every_step = model(
            u,
            koopman_steps=1,
            repeat_steps=4,
            dt=1000.0,
            rollout_type="latent",
        )
        one_block = model(
            u,
            koopman_steps=4,
            repeat_steps=1,
            dt=1000.0,
            rollout_type="latent",
        )

        self.assertGreater(float(jnp.max(jnp.abs(every_step - one_block))), 1e-6)

    def test_trajectory_context_supports_asymmetric_physical_schedule(self):
        model = _model("trajectory")
        u = jnp.linspace(-1.0, 1.0, 16, dtype=jnp.float32).reshape(2, 8, 1)

        physical, latent = model.rollout_with_latent(
            u,
            dt=1000.0,
            rollout_type="physical",
            rollout_schedule=(2, 1),
        )

        self.assertEqual(physical.shape, (2, 3, 8, 1))
        self.assertEqual(latent.shape, (2, 3, 8, 4))

    def test_boundary_instrumentation_reports_only_operational_boundaries(self):
        model = _model("trajectory")
        model.eval()
        u = jnp.linspace(-1.0, 1.0, 16, dtype=jnp.float32).reshape(2, 8, 1)

        metrics = model.rollout_boundary_metrics(
            u,
            koopman_steps=1,
            repeat_steps=3,
            dt=1000.0,
        )

        self.assertEqual(
            set(metrics),
            {
                "latent_closure_relative_l2",
                "gram_energy_relative_jump",
                "counterfactual_eig_frequency_relative_jump",
                "physical_reconstruction_relative_l2",
            },
        )
        for values in metrics.values():
            self.assertEqual(values.shape, (2, 2))
            self.assertTrue(bool(jnp.all(jnp.isfinite(values))))
            self.assertTrue(bool(jnp.all(values >= 0.0)))

        no_boundary = model.rollout_boundary_metrics(
            u,
            koopman_steps=3,
            repeat_steps=1,
            dt=1000.0,
        )
        for values in no_boundary.values():
            self.assertEqual(values.shape, (2, 0))


if __name__ == "__main__":
    unittest.main()
