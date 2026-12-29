import os
import unittest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from flax import nnx
import jax.numpy as jnp

from configs.gukno import get_config
from examples.utils.model_factories import create_gukno
from examples.utils.problem_specs import PROBLEM_SPECS


class OrthogonalKoopman2DTest(unittest.TestCase):
    def test_conditional_eigenvalues_preserve_batch_after_spatial_pooling(self):
        config = get_config()
        config.arch.koopman_matrix = "orthogonal_factorized"
        config.arch.koopman_dim = 8
        config.arch.koopman_rank = 1.0
        config.arch.hidden_dim = 8
        config.arch.modes = 4
        config.arch.num_layers = 1
        config.arch.autoencoder_args.num_layers = 1
        config.arch.spectral_conv_type = "factorized"
        config.arch.gram_matrix = False
        model = create_gukno(
            PROBLEM_SPECS["zk"],
            config.arch,
            rngs=nnx.Rngs(params=0, dropout=1),
        )
        latent = jnp.ones((2, 8, 8, 8), dtype=jnp.float32)

        context = model.spectral_context(latent)
        evolved = model.evolve_latent(latent, jnp.asarray([0.1, 0.2]))

        self.assertEqual(context.shape, (2, 4))
        self.assertEqual(evolved.shape, (2, 2, 8, 8, 8))
        self.assertTrue(jnp.all(jnp.isfinite(evolved)))


if __name__ == "__main__":
    unittest.main()
