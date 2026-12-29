from __future__ import annotations

import unittest

from flax import nnx
import jax
import jax.numpy as jnp

# Initialize the networks package before importing decomposition modules.  The
# package exports GUKNO from ``__init__``, whose latent-state registry imports
# the same decomposition modules.
from gukno.networks.gukno import GUKNO as _GUKNO  # noqa: F401
from gukno.matrices.orthogonal_decomposition import OrthogonalDecompositionMatrix
from gukno.matrices.unitary_decomposition import UnitaryDecompositionMatrix
from gukno.networks.backbones.siren import Siren
from gukno.utils.optimizers import _muon_weight_dimension_numbers
from configs.gukno import get_config
from examples.utils.wandb_utils import get_wandb_tags


class RealOrthogonalRegressionTest(unittest.TestCase):
    def test_factorized_eigenvalue_networks_have_matching_default_depth(self):
        real = OrthogonalDecompositionMatrix(
            8,
            4,
            eigval_network=True,
            eigval_network_type="siren",
            gram_matrix=False,
            method="muon",
            rngs=nnx.Rngs(params=0, dropout=1),
        )
        complex_ = UnitaryDecompositionMatrix(
            8,
            4,
            eigval_network=True,
            eigval_network_type="siren",
            gram_matrix=False,
            method="muon",
            rngs=nnx.Rngs(params=0, dropout=1),
        )

        self.assertEqual(
            real.S.eigvals.mlp.num_blocks,
            complex_.S.eigvals.mlp.num_blocks,
        )

    def test_muon_mask_does_not_treat_vmapped_bias_as_matrix_weight(self):
        bias_path = (
            jax.tree_util.DictKey("koopman"),
            jax.tree_util.DictKey("eigvals"),
            jax.tree_util.DictKey("hidden_layers"),
            jax.tree_util.DictKey("linear"),
            jax.tree_util.DictKey("bias"),
        )
        kernel_path = bias_path[:-1] + (jax.tree_util.DictKey("kernel"),)

        self.assertIsNone(
            _muon_weight_dimension_numbers(
                bias_path,
                jnp.zeros((1, 45), dtype=jnp.float32),
            )
        )
        self.assertEqual(
            _muon_weight_dimension_numbers(
                kernel_path,
                jnp.zeros((1, 45, 45), dtype=jnp.float32),
            ),
            __import__("optax").contrib.MuonDimensionNumbers(-2, -1),
        )

    def test_hidden_siren_scan_matches_explicit_block(self):
        model = Siren(
            4,
            3,
            5,
            3,
            w0=30.0,
            w0_initial=30.0,
            rngs=nnx.Rngs(params=4),
        )
        # Exercise the high-phase regime that previously diverged between a
        # fused GPU scan and an explicit application of the same block.
        model.hidden_layers.linear.bias[...] = jnp.linspace(
            -1.5,
            1.5,
            5,
        )[None, :]
        x = jnp.linspace(-0.5, 0.5, 16, dtype=jnp.float32).reshape(4, 4)

        first = model.first_layer(x)
        hidden = jnp.sin(
            model.hidden_layers.w0
            * (
                first @ model.hidden_layers.linear.kernel[0]
                + model.hidden_layers.linear.bias[0]
            )
        )
        expected = model.last_layer(hidden)

        self.assertTrue(
            bool(jnp.allclose(model(x), expected, rtol=1e-5, atol=1e-5))
        )

    def test_orthogonal_ablation_is_not_tagged_as_unitary(self):
        config = get_config()
        config.arch.koopman_matrix = "orthogonal_factorized"

        tags = get_wandb_tags(config)

        self.assertIn("Orthogonal Factorized Koopman Matrix", tags)
        self.assertNotIn("Unitary Factorized Koopman Matrix", tags)


if __name__ == "__main__":
    unittest.main()
