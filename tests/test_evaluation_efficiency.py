from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax.numpy as jnp
import numpy as np

from examples.utils.evaluation import (
    _batch_metric_squares,
    evaluate_gukno_rollout_paths,
    evaluate_model,
)
from examples.utils.problem_specs import ConservedQuantitySpec, ProblemSpec
from gukno.utils.error_metrics import fourier_nmse, h1_nmse, nmse


def _reference_base_metrics(spec, prediction, target, initial):
    dx = spec.dx(initial)
    reduce_axes = (0, -1)
    return {
        r"$L^2$": nmse(
            prediction,
            target,
            axis=spec.spatial_axes,
            dx=dx,
            periodic=spec.periodic,
        ).mean(reduce_axes),
        r"$H^1$": h1_nmse(
            prediction,
            target,
            axis=spec.spatial_axes,
            dx=dx,
            periodic=spec.periodic,
        ).mean(reduce_axes),
        r"$\mathcal{F}^\text{low}$": fourier_nmse(
            prediction,
            target,
            axis=spec.spatial_axes,
            dx=dx,
            modes_ratio=[0.0, 0.1],
        ).mean(reduce_axes),
        r"$\mathcal{F}^\text{high}$": fourier_nmse(
            prediction,
            target,
            axis=spec.spatial_axes,
            dx=dx,
            modes_ratio=[0.1, 1.0],
        ).mean(reduce_axes),
    }


class _InitialStateModel:
    def eval(self):
        return None

    def inference(self, u0, t):
        return jnp.broadcast_to(
            u0[:, None],
            (u0.shape[0], len(t), *u0.shape[1:]),
        )


class _OffsetInitialStateModel:
    def __init__(self, offset):
        self.offset = offset

    def eval(self):
        return None

    def inference(self, u0, t):
        return jnp.broadcast_to(
            u0[:, None] + self.offset,
            (u0.shape[0], len(t), *u0.shape[1:]),
        )


class _MicrobatchRecordingModel:
    dt = 0.1
    dt_koop = 0.2

    def __init__(self):
        self.calls = []

    def eval(self):
        return None

    def inference(self, u0, t, **kwargs):
        self.calls.append((u0.shape[0], len(t), kwargs))
        return jnp.broadcast_to(
            u0[:, None],
            (u0.shape[0], len(t), *u0.shape[1:]),
        )


class EvaluationEfficiencyTest(unittest.TestCase):
    def setUp(self):
        self.spec = ProblemSpec(
            name="test",
            spatial_dims=1,
            spatial_axes=(-2,),
            domain=(1.0,),
            train_spatial_discretization=(8,),
            train_temporal_resolution=5,
        )

    def test_fused_metric_kernel_matches_original_formulas(self):
        target = jnp.linspace(-1.0, 1.0, 2 * 4 * 8).reshape(2, 4, 8, 1)
        prediction = 0.9 * target + 0.02
        initial = target[:, 0]

        expected = _reference_base_metrics(
            self.spec,
            prediction,
            target,
            initial,
        )
        actual = _batch_metric_squares(
            spec=self.spec,
            u_pred=prediction,
            u_target=target,
            u0_physical=initial,
        )

        self.assertEqual(set(actual), set(expected))
        for name in expected:
            np.testing.assert_allclose(
                actual[name],
                expected[name],
                rtol=2e-6,
                atol=1e-7,
            )

    def test_evaluation_weights_unequal_final_batch_by_sample_count(self):
        batches = [
            (
                jnp.asarray([[[1.0]], [[2.0]]]),
                jnp.ones((2, 4, 1, 1)),
            ),
            (
                jnp.asarray([[[3.0]]]),
                jnp.ones((1, 4, 1, 1)),
            ),
        ]
        actual = evaluate_model(
            _InitialStateModel(),
            batches,
            problem=self.spec,
            aggregate_values=False,
            inv_standardize_fn=lambda x: x,
            t_end=1.0,
        )

        u0 = jnp.concatenate([batch[0] for batch in batches], axis=0)
        target = jnp.concatenate([batch[1] for batch in batches], axis=0)
        prediction = jnp.broadcast_to(
            u0[:, None],
            target.shape,
        )
        expected_squares = _batch_metric_squares(
            spec=self.spec,
            u_pred=prediction,
            u_target=target,
            u0_physical=u0,
        )
        expected = {name: jnp.sqrt(value) for name, value in expected_squares.items()}
        for name in expected:
            np.testing.assert_allclose(
                actual[name],
                expected[name],
                rtol=2e-6,
                atol=1e-7,
            )

    def test_conserved_quantity_uses_dataset_global_nrmse(self):
        def mass(u, dx=1.0, axes=(-2,)):
            return jnp.sum(u, axis=axes) * dx

        spec = ProblemSpec(
            name="test",
            spatial_dims=1,
            spatial_axes=(-2,),
            domain=(1.0,),
            train_spatial_discretization=(8,),
            train_temporal_resolution=5,
            conserved_quantities=(
                ConservedQuantitySpec(r"$\mathcal{M}$", mass),
            ),
        )
        # Put each sample in its own batch to exercise cross-batch reduction.
        # Per-sample relative errors are 100 and 0.05, whereas the desired
        # dataset-level nRMSE is sqrt((0.1^2 + 0.1^2) / (0.001^2 + 2^2)).
        batches = []
        for value in (0.001, 2.0):
            u0 = jnp.full((1, 8, 1), value)
            target = jnp.broadcast_to(u0[:, None], (1, 4, 8, 1))
            batches.append((u0, target))

        actual = evaluate_model(
            _OffsetInitialStateModel(0.1),
            batches,
            problem=spec,
            aggregate_values=False,
            inv_standardize_fn=lambda x: x,
            t_end=1.0,
        )
        expected = np.sqrt((0.1**2 + 0.1**2) / (0.001**2 + 2.0**2))
        np.testing.assert_allclose(
            actual[r"$\mathcal{M}$"],
            expected,
            rtol=2e-6,
            atol=1e-7,
        )

    def test_highres_uses_endpoint_queries_and_path_microbatches(self):
        model = _MicrobatchRecordingModel()
        u0 = jnp.ones((4, 8, 1))
        target = jnp.ones((4, 4, 8, 1))

        metrics = evaluate_gukno_rollout_paths(
            model,
            [(u0, target)],
            problem=self.spec,
            aggregate_values=False,
            block_dt=0.2,
            inv_standardize_fn=lambda x: x,
            t_end=0.4,
            path_microbatch_sizes={
                "1-latent": 4,
                "2-latent": 2,
                "block-latent": 2,
                "all-latent": 1,
            },
        )

        self.assertEqual(
            tuple(metrics),
            ("1-latent", "2-latent", "block-latent", "all-latent"),
        )
        calls_by_path = {}
        for batch_size, time_steps, kwargs in model.calls:
            path = (
                "all-latent"
                if kwargs.get("rollout_type") == "no_rollout"
                else {
                    0.05: "1-latent",
                    0.1: "2-latent",
                    0.2: "block-latent",
                }[round(float(kwargs["dt_koop"]), 2)]
            )
            calls_by_path.setdefault(path, []).append((batch_size, time_steps))

        self.assertEqual(calls_by_path["1-latent"], [(4, 8)])
        self.assertEqual(calls_by_path["2-latent"], [(2, 4), (2, 4)])
        self.assertEqual(calls_by_path["block-latent"], [(2, 4), (2, 4)])
        self.assertEqual(calls_by_path["all-latent"], [(1, 4)] * 4)

    def test_highres_can_evaluate_one_selected_path(self):
        model = _MicrobatchRecordingModel()
        u0 = jnp.ones((4, 8, 1))
        target = jnp.ones((4, 4, 8, 1))

        metrics = evaluate_gukno_rollout_paths(
            model,
            [(u0, target)],
            problem=self.spec,
            aggregate_values=False,
            block_dt=0.2,
            inv_standardize_fn=lambda x: x,
            t_end=0.4,
            path_names=("block-latent",),
            path_microbatch_sizes={"block-latent": 2},
        )

        self.assertEqual(tuple(metrics), ("block-latent",))
        self.assertEqual(
            model.calls,
            [
                (2, 4, {"dt_koop": 0.2, "rollout_type": "physical"}),
                (2, 4, {"dt_koop": 0.2, "rollout_type": "physical"}),
            ],
        )

    def test_native_grid_evaluates_block_and_one_step_paths(self):
        model = _MicrobatchRecordingModel()
        u0 = jnp.ones((2, 8, 1))
        target = jnp.ones((2, 4, 8, 1))

        metrics = evaluate_gukno_rollout_paths(
            model,
            [(u0, target)],
            problem=self.spec,
            aggregate_values=False,
            block_dt=0.2,
            inv_standardize_fn=lambda x: x,
            t_end=0.4,
            resolution_factor=1,
            path_names=("block-latent", "1-latent"),
        )

        self.assertEqual(tuple(metrics), ("block-latent", "1-latent"))
        self.assertEqual(
            [(batch, steps) for batch, steps, _ in model.calls],
            [(2, 4), (2, 4)],
        )
        self.assertAlmostEqual(model.calls[0][2]["dt_koop"], 0.2)
        self.assertAlmostEqual(model.calls[1][2]["dt_koop"], 0.1)
        self.assertTrue(
            all(
                kwargs["rollout_type"] == "physical"
                for _, _, kwargs in model.calls
            )
        )


if __name__ == "__main__":
    unittest.main()
