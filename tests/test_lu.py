from __future__ import annotations

import os
import unittest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from flax import nnx
import jax
import jax.numpy as jnp
from jax.scipy.linalg import lu_solve
import numpy as np

from gukno.matrices.lu import DerivedCache, LUDecomposition
from gukno.utils.checkpointing import _refresh_derived_caches


class LUDecompositionTest(unittest.TestCase):
    def _fixed(self):
        return LUDecomposition(
            8,
            rngs=nnx.Rngs(0),
            param_dtype=jnp.complex64,
            trainable=False,
        )

    def test_fixed_matrix_and_inverse_are_cached(self):
        mixer = self._fixed()
        matrix = mixer.matrix
        inverse = mixer.inverse_matrix

        mixer.L[...] = mixer.L[...] + (0.25 + 0.1j)

        np.testing.assert_array_equal(np.asarray(mixer.matrix), np.asarray(matrix))
        np.testing.assert_array_equal(
            np.asarray(mixer.inverse_matrix),
            np.asarray(inverse),
        )

    def test_refresh_rebuilds_fixed_cache_from_authoritative_lu_state(self):
        mixer = self._fixed()
        original = mixer.matrix
        mixer.L[...] = mixer.L[...] + (0.25 + 0.1j)

        _refresh_derived_caches(mixer)

        self.assertGreater(float(jnp.max(jnp.abs(mixer.matrix - original))), 1e-3)
        identity = jnp.eye(mixer.dim, dtype=mixer.param_dtype)
        np.testing.assert_allclose(
            np.asarray(mixer.inverse_matrix @ mixer.matrix),
            np.asarray(identity),
            rtol=2e-5,
            atol=2e-5,
        )

    def test_fixed_decode_matches_legacy_lu_solve(self):
        mixer = self._fixed()
        key_real, key_imag = jax.random.split(jax.random.key(1))
        y = (
            jax.random.normal(key_real, (3, 16, mixer.dim))
            + 1j * jax.random.normal(key_imag, (3, 16, mixer.dim))
        ).astype(jnp.complex64)
        packed_lu = (
            mixer.l_matrix
            + mixer.u_matrix
            - jnp.eye(mixer.dim, dtype=mixer.param_dtype)
        )
        expected = jax.vmap(lu_solve, (None, 0))(
            (packed_lu, mixer.piv[...]),
            y.reshape(-1, mixer.dim),
        ).reshape(y.shape)

        np.testing.assert_allclose(
            np.asarray(mixer.decode(y)),
            np.asarray(expected),
            rtol=2e-5,
            atol=2e-5,
        )

        def legacy_loss(value):
            decoded = jax.vmap(lu_solve, (None, 0))(
                (packed_lu, mixer.piv[...]),
                value.reshape(-1, mixer.dim),
            ).reshape(value.shape)
            return jnp.mean(jnp.abs(decoded) ** 2)

        cached_gradient = jax.grad(
            lambda value: jnp.mean(jnp.abs(mixer.decode(value)) ** 2)
        )(y)
        legacy_gradient = jax.grad(legacy_loss)(y)
        np.testing.assert_allclose(
            np.asarray(cached_gradient),
            np.asarray(legacy_gradient),
            rtol=3e-5,
            atol=3e-5,
        )

    def test_trainable_matrix_remains_parameter_derived(self):
        mixer = LUDecomposition(
            8,
            rngs=nnx.Rngs(0),
            param_dtype=jnp.float32,
            trainable=True,
        )
        original = mixer.matrix

        self.assertFalse(hasattr(mixer, "_matrix_cache"))
        mixer.L[...] = mixer.L[...] + 0.25

        self.assertGreater(float(jnp.max(jnp.abs(mixer.matrix - original))), 1e-3)

    def test_cache_is_omitted_and_rebuilt_for_checkpoint_compatibility(self):
        source = self._fixed()
        source.L[...] = source.L[...] + (0.05 + 0.02j)
        source.refresh_cache()
        saved = nnx.to_pure_dict(nnx.state(source, nnx.Not(DerivedCache)))

        self.assertNotIn("_matrix_cache", saved)
        self.assertNotIn("_inverse_matrix_cache", saved)

        target = LUDecomposition(
            8,
            rngs=nnx.Rngs(99),
            param_dtype=jnp.complex64,
            trainable=False,
        )
        graphdef, state = nnx.split(target)
        nnx.replace_by_pure_dict(state, saved)
        target = nnx.merge(graphdef, state)
        _refresh_derived_caches(target)

        np.testing.assert_allclose(
            np.asarray(target.matrix),
            np.asarray(source.matrix),
            rtol=0.0,
            atol=0.0,
        )
        np.testing.assert_allclose(
            np.asarray(target.inverse_matrix),
            np.asarray(source.inverse_matrix),
            rtol=0.0,
            atol=0.0,
        )


if __name__ == "__main__":
    unittest.main()
