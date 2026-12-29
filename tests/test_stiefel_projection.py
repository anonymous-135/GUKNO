from __future__ import annotations

import unittest
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from flax import nnx
import jax.numpy as jnp
import numpy as np

from configs.common import get_config
from gukno.matrices.stiefel import (
    StiefelMatrix,
    count_direct_stiefel_matrices,
    project_stiefel_matrices,
    project_to_stiefel,
)
from gukno.training.loop import _should_project_stiefel, update_ema_model


def _gram_error(matrix):
    identity = jnp.eye(matrix.shape[1], dtype=matrix.dtype)
    return float(jnp.linalg.norm(matrix.conj().T @ matrix - identity, ord=2))


class _ProjectionModel(nnx.Module):
    def __init__(self, dtype=jnp.complex64):
        self.square = StiefelMatrix(
            6,
            6,
            method="muon",
            rngs=nnx.Rngs(1),
            param_dtype=dtype,
        )
        self.rectangular = StiefelMatrix(
            3,
            6,
            method="muon",
            rngs=nnx.Rngs(2),
            param_dtype=dtype,
        )
        self.unconstrained = nnx.Param(jnp.asarray(3.0, dtype=jnp.float32))


def _distort(matrix: StiefelMatrix):
    # Match the roughly 1e-3 Gram drift observed in trained checkpoints. The
    # Taylor projection is intentionally a local cleanup, not a global polar
    # decomposition for arbitrarily ill-conditioned matrices.
    scales = jnp.linspace(0.999, 1.001, matrix.d_in, dtype=jnp.float32)
    scales = scales.astype(matrix.matrix.dtype)
    matrix.q.stiefel[...] = matrix.matrix @ jnp.diag(scales)


def _rotate_columns(matrix: StiefelMatrix):
    angles = jnp.linspace(0.02, 0.12, matrix.d_in, dtype=jnp.float32)
    phases = jnp.exp(1j * angles).astype(matrix.matrix.dtype)
    matrix.q.stiefel[...] = matrix.matrix @ jnp.diag(phases)


class StiefelProjectionTest(unittest.TestCase):
    def test_degree_two_projects_square_and_rectangular_real_and_complex(self):
        for dtype in (jnp.float32, jnp.complex64):
            model = _ProjectionModel(dtype)
            for matrix in (model.square, model.rectangular):
                with self.subTest(dtype=dtype, shape=matrix.matrix.shape):
                    _distort(matrix)
                    before = _gram_error(matrix.matrix)
                    projected = project_to_stiefel(matrix.matrix)

                    self.assertGreater(before, 1e-3)
                    self.assertLess(_gram_error(projected), 2e-5)

    def test_graph_projection_updates_every_direct_stiefel_matrix_only(self):
        model = _ProjectionModel()
        _distort(model.square)
        _distort(model.rectangular)
        unconstrained_before = np.asarray(model.unconstrained[...]).copy()

        self.assertEqual(count_direct_stiefel_matrices(model), 2)
        project_stiefel_matrices(model, "taylor_degree2", 1)

        self.assertLess(_gram_error(model.square.matrix), 2e-5)
        self.assertLess(_gram_error(model.rectangular.matrix), 2e-5)
        np.testing.assert_array_equal(
            np.asarray(model.unconstrained[...]),
            unconstrained_before,
        )

    def test_graph_projection_does_not_trace_unrelated_module_state(self):
        model = _ProjectionModel()
        # A whole-module NNX JIT attempts to trace every variable in the
        # graph. Production models contain much larger unrelated rollout
        # state, which caused the tiny Stiefel cleanup to compile with a
        # 53--112 GiB memory estimate. Projection must touch only its matrices.
        model.unrelated = nnx.Variable("not-a-jax-array")

        project_stiefel_matrices(model)

        self.assertEqual(model.unrelated.get_value(), "not-a-jax-array")

    def test_ema_model_can_be_projected_after_averaging(self):
        model = _ProjectionModel()
        ema = nnx.EMA(model, decay=0.5, only=nnx.Param)
        ema_model = ema.apply_to(nnx.clone(model))

        _rotate_columns(model.square)
        _rotate_columns(model.rectangular)
        update_ema_model(ema, model)

        self.assertGreater(_gram_error(ema_model.square.matrix), 1e-4)
        self.assertGreater(_gram_error(ema_model.rectangular.matrix), 1e-4)

        project_stiefel_matrices(ema_model, "taylor_degree2", 1)

        self.assertLess(_gram_error(ema_model.square.matrix), 2e-5)
        self.assertLess(_gram_error(ema_model.rectangular.matrix), 2e-5)

    def test_projection_cadence_includes_terminal_update(self):
        self.assertFalse(_should_project_stiefel(99, 750, 100))
        self.assertTrue(_should_project_stiefel(100, 750, 100))
        self.assertTrue(_should_project_stiefel(700, 750, 100))
        self.assertTrue(_should_project_stiefel(750, 750, 100))
        self.assertFalse(_should_project_stiefel(750, 750, None))

    def test_projection_uses_recommended_defaults(self):
        config = get_config().training

        self.assertEqual(config.stiefel_projection_every_steps, 100)
        self.assertEqual(config.stiefel_projection_method, "taylor_degree2")
        self.assertEqual(config.stiefel_projection_iterations, 1)


if __name__ == "__main__":
    unittest.main()
