from __future__ import annotations

import os
import unittest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from flax import nnx
import jax
import jax.numpy as jnp

from gukno.matrices.fixed_channel_mixing import (
    FIXED_CHANNEL_MIXING_TYPES,
    LEARNABLE_CHANNEL_MIXING_TYPES,
    FixedChannelMixing,
    LearnableSVDChannelMixing,
    high_precision_inverse,
    make_fixed_channel_matrices,
)
from gukno.networks.autoencoders.glow import GlowBlock


class FixedChannelMixingTest(unittest.TestCase):
    def _mixer(self, matrix_type: str, dtype=jnp.float32, dim: int = 8):
        return FixedChannelMixing(
            dim,
            matrix_type=matrix_type,
            rngs=nnx.Rngs(params=7),
            param_dtype=dtype,
        )

    def test_all_fixed_mixers_have_no_parameters_and_are_invertible(self):
        for dtype in (jnp.float32, jnp.complex64):
            for matrix_type in sorted(FIXED_CHANNEL_MIXING_TYPES):
                with self.subTest(dtype=dtype, matrix_type=matrix_type):
                    mixer = self._mixer(matrix_type, dtype=dtype)
                    identity = jnp.eye(mixer.dim, dtype=dtype)

                    self.assertEqual(len(nnx.state(mixer, nnx.Param)), 0)
                    self.assertLess(
                        float(
                            jnp.max(
                                jnp.abs(
                                    mixer.matrix @ mixer.inverse_matrix
                                    - identity
                                )
                            )
                        ),
                        2e-5,
                    )

                    x = jax.random.normal(
                        jax.random.key(11),
                        (2, 5, mixer.dim),
                        dtype=dtype,
                    )
                    encoded, ldj = mixer.encode_and_ldj(
                        x,
                        jnp.zeros((2,), dtype=x.real.dtype),
                        spatial_dims=1,
                    )
                    decoded, restored_ldj = mixer.decode_and_ldj(
                        encoded,
                        ldj,
                        spatial_dims=1,
                    )
                    self.assertLess(
                        float(jnp.max(jnp.abs(decoded - x))),
                        5e-5,
                    )
                    self.assertLess(
                        float(jnp.max(jnp.abs(restored_ldj))),
                        1e-6,
                    )

    def test_unitary_is_orthogonal_for_real_and_unitary_for_complex(self):
        for dtype in (jnp.float32, jnp.complex64):
            with self.subTest(dtype=dtype):
                matrix = self._mixer("unitary", dtype=dtype).matrix
                identity = jnp.eye(matrix.shape[0], dtype=dtype)
                self.assertLess(
                    float(
                        jnp.max(jnp.abs(matrix.conj().T @ matrix - identity))
                    ),
                    2e-5,
                )

    def test_permutation_uses_transpose_as_its_exact_inverse(self):
        mixer = self._mixer("permutation", dtype=jnp.complex64)

        self.assertTrue(bool(jnp.array_equal(mixer.inverse_matrix, mixer.matrix.T)))
        self.assertTrue(bool(jnp.all(jnp.sum(mixer.matrix.real, axis=0) == 1)))
        self.assertTrue(bool(jnp.all(jnp.sum(mixer.matrix.real, axis=1) == 1)))

    def test_inverse_helper_computes_in_high_precision(self):
        matrix = jax.random.normal(
            jax.random.key(7),
            (16, 16),
            dtype=jnp.complex64,
        )
        inverse = high_precision_inverse(matrix)
        with jax.enable_x64(True), jax.default_matmul_precision("highest"):
            expected = jnp.linalg.inv(matrix.astype(jnp.complex128)).astype(
                jnp.complex64
            )
        ordinary_precision = jnp.linalg.inv(matrix)

        self.assertTrue(bool(jnp.array_equal(inverse, expected)))
        self.assertFalse(bool(jnp.array_equal(inverse, ordinary_precision)))

    def test_volume_preserving_svd_spectrum_uses_requested_bounds(self):
        matrix, _ = make_fixed_channel_matrices(
            "svd_volume_preserving",
            8,
            key=jax.random.key(3),
            dtype=jnp.complex64,
            min_singular_value=0.5,
            max_singular_value=2.0,
        )
        singular_values = jnp.linalg.svd(matrix, compute_uv=False)

        self.assertAlmostEqual(float(singular_values[0]), 2.0, places=4)
        self.assertAlmostEqual(float(singular_values[-1]), 0.5, places=4)

    def test_volume_preserving_svd_has_condition_four_and_unit_volume(self):
        mixer = self._mixer("svd_volume_preserving", dtype=jnp.complex64)
        singular_values = jnp.linalg.svd(mixer.matrix, compute_uv=False)

        self.assertAlmostEqual(
            float(singular_values[0] / singular_values[-1]),
            4.0,
            places=3,
        )
        self.assertAlmostEqual(float(mixer.log_abs_determinant), 0.0, places=5)

    def test_learnable_svd_starts_with_bounded_singular_values(self):
        for dtype in (jnp.float32, jnp.complex64):
            with self.subTest(dtype=dtype):
                mixer = LearnableSVDChannelMixing(
                    8,
                    rngs=nnx.Rngs(params=7),
                    param_dtype=dtype,
                    min_singular_value=0.5,
                    max_singular_value=2.0,
                    volume_preserving=True,
                    method="muon",
                    dense_parameterization=False,
                )
                singular_values = jnp.linalg.svd(
                    mixer.matrix,
                    compute_uv=False,
                )
                self.assertAlmostEqual(float(singular_values[0]), 2.0, places=4)
                self.assertAlmostEqual(float(singular_values[-1]), 0.5, places=4)
                self.assertAlmostEqual(
                    float(mixer.log_abs_determinant),
                    0.0,
                    places=6,
                )

    def test_glow_block_dispatches_every_new_fixed_type(self):
        for dtype in (jnp.float32, jnp.complex64):
            for matrix_type in sorted(FIXED_CHANNEL_MIXING_TYPES):
                with self.subTest(dtype=dtype, matrix_type=matrix_type):
                    complex_valued = jnp.issubdtype(dtype, jnp.complexfloating)
                    block = GlowBlock(
                        4,
                        rngs=nnx.Rngs(params=0, dropout=1),
                        spatial_dims=1,
                        coupling_type="additive",
                        param_dtype=dtype,
                        channel_mixing=matrix_type,
                        hidden_dim=4,
                        modes=4,
                        norm=None,
                        complex_input=complex_valued,
                        complex_output=complex_valued,
                        complex_weights=complex_valued,
                    )
                    self.assertIsInstance(block.channel_mixing, FixedChannelMixing)
                    x = jax.random.normal(
                        jax.random.key(19),
                        (2, 8, 4),
                        dtype=dtype,
                    )
                    decoded = block.decode(block.encode(x))
                    self.assertLess(
                        float(jnp.max(jnp.abs(decoded - x))),
                        2e-4,
                    )

    def test_glow_block_dispatches_fixed_lu_for_both_dtypes(self):
        for dtype in (jnp.float32, jnp.complex64):
            with self.subTest(dtype=dtype):
                complex_valued = jnp.issubdtype(dtype, jnp.complexfloating)
                block = GlowBlock(
                    4,
                    rngs=nnx.Rngs(params=0, dropout=1),
                    spatial_dims=1,
                    coupling_type="additive",
                    param_dtype=dtype,
                    channel_mixing="lu",
                    hidden_dim=4,
                    modes=4,
                    norm=None,
                    complex_input=complex_valued,
                    complex_output=complex_valued,
                    complex_weights=complex_valued,
                )
                self.assertEqual(len(nnx.state(block.channel_mixing, nnx.Param)), 0)
                x = jax.random.normal(
                    jax.random.key(19),
                    (2, 8, 4),
                    dtype=dtype,
                )
                decoded = block.decode(block.encode(x))
                self.assertLess(
                    float(jnp.max(jnp.abs(decoded - x))),
                    2e-4,
                )

    def test_glow_block_dispatches_every_learnable_type(self):
        for dtype in (jnp.float32, jnp.complex64):
            for matrix_type in sorted(LEARNABLE_CHANNEL_MIXING_TYPES):
                with self.subTest(dtype=dtype, matrix_type=matrix_type):
                    complex_valued = jnp.issubdtype(dtype, jnp.complexfloating)
                    block = GlowBlock(
                        4,
                        rngs=nnx.Rngs(params=0, dropout=1),
                        spatial_dims=1,
                        coupling_type="additive",
                        param_dtype=dtype,
                        channel_mixing=matrix_type,
                        stiefel_method="muon",
                        stiefel_dense_parameterization=False,
                        hidden_dim=4,
                        modes=4,
                        norm=None,
                        complex_input=complex_valued,
                        complex_output=complex_valued,
                        complex_weights=complex_valued,
                    )
                    self.assertGreater(
                        len(nnx.state(block.channel_mixing, nnx.Param)),
                        0,
                    )
                    x = jax.random.normal(
                        jax.random.key(19),
                        (2, 8, 4),
                        dtype=dtype,
                    )
                    encoded, ldj = block.channel_mixing.encode_and_ldj(
                        x,
                        jnp.zeros((2,), dtype=jnp.float32),
                        spatial_dims=1,
                    )
                    decoded, restored_ldj = block.channel_mixing.decode_and_ldj(
                        encoded,
                        ldj,
                        spatial_dims=1,
                    )
                    self.assertLess(float(jnp.max(jnp.abs(decoded - x))), 2e-4)
                    self.assertLess(float(jnp.max(jnp.abs(restored_ldj))), 1e-5)


if __name__ == "__main__":
    unittest.main()
