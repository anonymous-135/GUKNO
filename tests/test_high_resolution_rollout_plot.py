from __future__ import annotations

import unittest
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import jax.numpy as jnp
import matplotlib
import numpy as np
from matplotlib.colors import LogNorm

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.utils.evaluation import (
    evaluate_gukno_rollout_paths,
    periodic_fourier_resample_1d,
    predict_gukno_rollout_paths,
    resample_spatial_state,
)
from examples.utils.problem_specs import ConservedQuantitySpec, ProblemSpec
from examples.utils.training import (
    _make_final_eval_fn,
    _make_final_plot_fn,
    _max_training_rollout_block_steps,
    _rollout_plot_titles,
    _select_preferred_rollout_path,
)
from gukno.utils.plotting import plot_predictions
from ml_collections import ConfigDict


class _RecordingModel:
    dt = 0.1
    dt_koop = 0.25

    def __init__(self):
        self.calls = []

    def eval(self):
        return None

    def inference(self, u0, t, **kwargs):
        self.calls.append(kwargs)
        return jnp.broadcast_to(
            u0[:, None],
            (u0.shape[0], t.shape[0], *u0.shape[1:]),
        )


class HighResolutionRolloutPlotTest(unittest.TestCase):
    def test_rollout_metrics_cover_every_validation_batch(self):
        spec = ProblemSpec(
            name="test",
            spatial_dims=1,
            spatial_axes=(-2,),
            domain=(1.0,),
            train_spatial_discretization=(8,),
            train_temporal_resolution=3,
        )
        model = _RecordingModel()
        batches = [
            (
                jnp.ones((1, 8, 1)),
                jnp.ones((1, 2, 8, 1)),
            ),
            (
                jnp.full((1, 8, 1), 1.1),
                jnp.ones((1, 2, 8, 1)),
            ),
        ]

        metrics = evaluate_gukno_rollout_paths(
            model,
            batches,
            problem=spec,
            aggregate_values=False,
            t_end=0.2,
            block_dt=0.2,
            inv_standardize_fn=lambda x: x,
        )

        self.assertEqual(
            tuple(metrics),
            ("1-latent", "2-latent", "block-latent", "all-latent"),
        )
        self.assertEqual(len(model.calls), 8)
        self.assertTrue(
            all(
                values.shape == (2,)
                for path_metrics in metrics.values()
                for values in path_metrics.values()
            )
        )
        self.assertTrue(jnp.all(metrics["1-latent"][r"$L^2$"] > 0.0))

    def test_rollout_metrics_support_2d_validation_batches(self):
        spec = ProblemSpec(
            name="test",
            spatial_dims=2,
            spatial_axes=(-3, -2),
            domain=(1.0, 1.0),
            train_spatial_discretization=(4, 4),
            train_temporal_resolution=3,
        )
        model = _RecordingModel()
        batches = [
            (
                jnp.full((1, 4, 4, 1), 1.1),
                jnp.ones((1, 2, 4, 4, 1)),
            ),
        ]

        metrics = evaluate_gukno_rollout_paths(
            model,
            batches,
            problem=spec,
            aggregate_values=False,
            t_end=0.2,
            block_dt=0.2,
            inv_standardize_fn=lambda x: x,
        )

        self.assertEqual(
            tuple(metrics),
            ("1-latent", "2-latent", "block-latent", "all-latent"),
        )
        self.assertTrue(
            all(
                values.shape == (2,)
                for path_metrics in metrics.values()
                for values in path_metrics.values()
            )
        )

    def test_preferred_rollout_path_defaults_to_block_even_when_l2_is_worse(self):
        rollout_metrics = {
            "1-latent": {"l2": jnp.asarray([1.0, 4.0])},
            "block-latent": {"l2": jnp.asarray([9.0, 36.0])},
        }

        preferred_path, canonical = _select_preferred_rollout_path(
            rollout_metrics
        )

        self.assertEqual(preferred_path, "block-latent")
        self.assertTrue(
            jnp.allclose(canonical["l2"], jnp.asarray([9.0, 36.0]))
        )

    def test_final_eval_uses_native_full_dataset_and_block_metrics(self):
        dataloader_calls = []
        spec = SimpleNamespace(
            name="test",
            spatial_dims=1,
            dataloaders_module=SimpleNamespace(
                get_dataloaders=lambda **kwargs: (
                    dataloader_calls.append(kwargs),
                    kwargs,
                )[1],
            ),
            t_end_for_split=lambda split: 0.2,
        )
        config = ConfigDict(
            {
                "seed": 0,
                "training": {"count_params": False},
                "dataloader": {"batch_size": 2},
                "loss_fn": {
                    "koopman_steps": 3,
                    "repeat_steps": 1,
                    "eval_koopman_steps": 1,
                    "additional_eval_koopman_steps": "",
                    "rollout_paths": "3;1,1,1",
                    "weights": {
                        "physical_prediction_loss_path_3": 1.0,
                        "koopman_prediction_loss_path_3": 1.0,
                        "physical_prediction_loss_path_1x1x1": 1.0,
                        "koopman_prediction_loss_path_1x1x1": 1.0,
                    },
                },
            }
        )
        path_values = {
            "1-latent": {r"$L^2$": jnp.asarray([1.0, 4.0])},
            "block-latent": {r"$L^2$": jnp.asarray([9.0, 36.0])},
        }
        evaluate = _make_final_eval_fn(spec, "gukno", config, split="validation")

        with (
            patch(
                "examples.utils.training.evaluate_model",
                return_value={r"$L^2$": jnp.asarray([0.5, 0.75])},
            ) as evaluate_model_mock,
            patch(
                "examples.utils.training.evaluate_gukno_rollout_paths",
                return_value=path_values,
            ) as rollout_paths_mock,
        ):
            _, metrics, metadata = evaluate(
                SimpleNamespace(dt=0.1),
                aggregate_values=False,
            )

        evaluate_model_mock.assert_not_called()
        self.assertEqual(len(dataloader_calls), 1)
        self.assertEqual(dataloader_calls[0]["split"], "validation")
        self.assertEqual(dataloader_calls[0]["steps"], "all")
        self.assertFalse(dataloader_calls[0]["drop_remainder"])
        self.assertEqual(
            rollout_paths_mock.call_args.kwargs["resolution_factor"],
            1,
        )
        self.assertEqual(
            rollout_paths_mock.call_args.kwargs["path_names"],
            ("block-latent", "1-latent"),
        )
        self.assertNotIn("coarse/l2", metrics)
        self.assertTrue(
            jnp.allclose(
                metrics["rollout/1_latent/l2"],
                jnp.asarray([1.0, 4.0]),
            )
        )
        self.assertTrue(
            jnp.allclose(metrics["l2"], jnp.asarray([9.0, 36.0]))
        )
        self.assertEqual(metadata["preferred_inference_path"], "block-latent")

    def test_final_eval_primary_path_can_be_overridden(self):
        spec = SimpleNamespace(
            name="test",
            spatial_dims=1,
            dataloaders_module=SimpleNamespace(
                get_dataloaders=lambda **kwargs: kwargs,
            ),
            t_end_for_split=lambda split: 0.2,
        )
        config = ConfigDict(
            {
                "seed": 0,
                "training": {"count_params": False},
                "dataloader": {"batch_size": 2},
                "evaluation": {"preferred_rollout_path": "1-latent"},
                "loss_fn": {
                    "koopman_steps": 1,
                    "repeat_steps": 8,
                    "eval_koopman_steps": 1,
                    "additional_eval_koopman_steps": "",
                    "rollout_paths": "8;1,1,1,1,1,1,1,1",
                    "weights": {
                        "physical_prediction_loss_path_8": 0.5,
                        "koopman_prediction_loss_path_8": 0.5,
                        "physical_prediction_loss_path_1x1x1x1x1x1x1x1": 0.5,
                        "koopman_prediction_loss_path_1x1x1x1x1x1x1x1": 0.5,
                    },
                },
            }
        )
        evaluate = _make_final_eval_fn(spec, "gukno", config, split="validation")
        path_values = {
            "block-latent": {r"$L^2$": jnp.asarray([2.0, 3.0])},
            "1-latent": {r"$L^2$": jnp.asarray([0.5, 0.75])},
        }

        with (
            patch(
                "examples.utils.training.evaluate_model",
                return_value={r"$L^2$": jnp.asarray([0.5, 0.75])},
            ) as evaluate_model_mock,
            patch(
                "examples.utils.training.evaluate_gukno_rollout_paths",
                return_value=path_values,
            ) as rollout_paths_mock,
        ):
            _, metrics, metadata = evaluate(
                SimpleNamespace(dt=0.1),
                aggregate_values=False,
            )

        evaluate_model_mock.assert_not_called()
        rollout_paths_mock.assert_called_once()
        self.assertTrue(
            jnp.allclose(metrics["l2"], jnp.asarray([0.5, 0.75]))
        )
        self.assertNotIn("coarse/l2", metrics)
        self.assertEqual(metadata["preferred_inference_path"], "1-latent")

    def test_final_plot_compares_native_stepwise_and_block_predictions(self):
        u0 = jnp.ones((1, 8, 1))
        target = jnp.ones((1, 4, 8, 1))
        spec = SimpleNamespace(
            name="test",
            spatial_dims=1,
            periodic=True,
            dataloaders_module=SimpleNamespace(
                get_dataloaders=lambda **kwargs: [(u0, target)],
            ),
            t_end_for_split=lambda split: 0.4,
            make_inv_standardize_fn=lambda: (lambda value: value),
        )
        config = ConfigDict(
            {
                "seed": 0,
                "training": {"count_params": False},
                "dataloader": {"batch_size": 2},
                "loss_fn": {
                    "koopman_steps": 1,
                    "repeat_steps": 8,
                    "eval_koopman_steps": 1,
                    "rollout_paths": "8;1,1,1,1,1,1,1,1",
                    "weights": {
                        "physical_prediction_loss_path_8": 0.5,
                        "koopman_prediction_loss_path_8": 0.5,
                        "physical_prediction_loss_path_1x1x1x1x1x1x1x1": 0.5,
                        "koopman_prediction_loss_path_1x1x1x1x1x1x1x1": 0.5,
                    },
                },
            }
        )
        make_plot = _make_final_plot_fn(
            spec,
            "gukno",
            config,
            split="validation",
        )
        predictions = {
            "1-latent": jnp.full_like(target, 1.1),
            "block-latent": jnp.full_like(target, 1.2),
        }
        figure = object()

        with (
            patch(
                "examples.utils.training.predict_gukno_rollout_paths",
                return_value=predictions,
            ) as rollout_paths_mock,
            patch(
                "examples.utils.training.plot_predictions",
                return_value=figure,
            ) as plot_predictions_mock,
        ):
            figures = make_plot(
                SimpleNamespace(dt=0.1, inference=lambda *_: None)
            )

        rollout_paths_mock.assert_called_once()
        self.assertEqual(
            rollout_paths_mock.call_args.kwargs["target_shape"],
            target.shape,
        )
        self.assertEqual(
            rollout_paths_mock.call_args.kwargs["path_names"],
            ("block-latent", "1-latent"),
        )
        self.assertAlmostEqual(
            rollout_paths_mock.call_args.kwargs["block_dt"],
            0.8,
        )
        self.assertEqual(figures, {"prediction": figure})
        self.assertEqual(
            plot_predictions_mock.call_args.kwargs["column_titles"],
            {
                "1-latent": "1-latent\ndt_koop = 1 dt",
                "block-latent": "block-latent\ndt_koop = 8 dt",
            },
        )

    def test_2d_final_rollout_evaluation_uses_loader_batch_and_microbatching(self):
        requested_batches = []
        spec = SimpleNamespace(
            name="test2d",
            spatial_dims=2,
            dataloaders_module=SimpleNamespace(
                get_dataloaders=lambda **kwargs: (
                    requested_batches.append(kwargs["batch_size"]),
                    kwargs,
                )[1],
            ),
            t_end_for_split=lambda split: 0.2,
        )
        config = ConfigDict(
            {
                "seed": 0,
                "training": {"count_params": False},
                "dataloader": {"batch_size": 16},
                "loss_fn": {
                    "koopman_steps": 1,
                    "repeat_steps": 8,
                    "eval_koopman_steps": 1,
                    "additional_eval_koopman_steps": "",
                    "rollout_paths": "8;1,1,1,1,1,1,1,1",
                    "weights": {
                        "physical_prediction_loss_path_8": 0.5,
                        "koopman_prediction_loss_path_8": 0.5,
                        "physical_prediction_loss_path_1x1x1x1x1x1x1x1": 0.5,
                        "koopman_prediction_loss_path_1x1x1x1x1x1x1x1": 0.5,
                    },
                },
            }
        )
        path_values = {
            path: {r"$L^2$": jnp.asarray([1.0, 2.0])}
            for path in (
                "block-latent",
                "1-latent",
            )
        }
        evaluate = _make_final_eval_fn(
            spec,
            "gukno",
            config,
            split="validation",
        )
        with (
            patch(
                "examples.utils.training.evaluate_gukno_rollout_paths",
                return_value=path_values,
            ),
        ):
            evaluate(SimpleNamespace(dt=0.1), aggregate_values=False)

        self.assertEqual(requested_batches, [16])

    def test_periodic_fourier_resampling_preserves_bandlimited_signal(self):
        coarse_x = jnp.linspace(0.0, 2.0 * jnp.pi, 8, endpoint=False)
        fine_x = jnp.linspace(0.0, 2.0 * jnp.pi, 16, endpoint=False)
        coarse = (jnp.sin(coarse_x) + 0.25 * jnp.cos(2.0 * coarse_x))[None, :, None]

        fine = periodic_fourier_resample_1d(coarse, 16)

        expected = (
            jnp.sin(fine_x) + 0.25 * jnp.cos(2.0 * fine_x)
        )[None, :, None]
        self.assertEqual(fine.shape, (1, 16, 1))
        self.assertTrue(jnp.allclose(fine, expected, atol=2e-6))
        self.assertTrue(jnp.allclose(fine[:, ::2], coarse, atol=1e-6))

    def test_periodic_fourier_resampling_splits_nyquist_mode(self):
        coarse = ((-1.0) ** jnp.arange(8))[None, :, None]
        fine_x = 2.0 * jnp.pi * jnp.arange(16) / 16

        fine = periodic_fourier_resample_1d(coarse, 16)

        expected = jnp.cos(4.0 * fine_x)[None, :, None]
        self.assertTrue(jnp.allclose(fine, expected, atol=2e-6))
        self.assertTrue(jnp.allclose(fine[:, ::2], coarse, atol=1e-6))

    def test_periodic_fourier_resampling_supports_2d_states(self):
        coarse_y = jnp.linspace(0.0, 2.0 * jnp.pi, 4, endpoint=False)
        coarse_x = jnp.linspace(0.0, 2.0 * jnp.pi, 4, endpoint=False)
        fine_y = jnp.linspace(0.0, 2.0 * jnp.pi, 8, endpoint=False)
        fine_x = jnp.linspace(0.0, 2.0 * jnp.pi, 8, endpoint=False)
        coarse = (
            jnp.sin(coarse_y[:, None]) + 0.5 * jnp.cos(coarse_x[None, :])
        )[None, :, :, None]

        fine = resample_spatial_state(
            coarse,
            (8, 8),
            periodic=True,
        )

        expected = (
            jnp.sin(fine_y[:, None]) + 0.5 * jnp.cos(fine_x[None, :])
        )[None, :, :, None]
        self.assertEqual(fine.shape, (1, 8, 8, 1))
        self.assertTrue(jnp.allclose(fine, expected, atol=2e-6))
        self.assertTrue(jnp.allclose(fine[:, ::2, ::2], coarse, atol=1e-6))

    def test_nonperiodic_resampling_retains_coarse_grid_points(self):
        coarse = jnp.arange(12.0).reshape(1, 3, 4, 1)

        fine = resample_spatial_state(
            coarse,
            (6, 8),
            periodic=False,
        )

        self.assertEqual(fine.shape, (1, 6, 8, 1))
        self.assertTrue(jnp.allclose(fine[:, ::2, ::2], coarse))

    def test_rollout_comparison_uses_four_distinct_paths(self):
        model = _RecordingModel()
        u0 = jnp.zeros((1, 16, 1))
        t = jnp.linspace(0.05, 1.0, 20)

        predictions = predict_gukno_rollout_paths(
            model,
            u0,
            t,
            block_dt=0.2,
        )

        self.assertEqual(
            tuple(predictions),
            ("1-latent", "2-latent", "block-latent", "all-latent"),
        )
        self.assertTrue(all(pred.shape == (1, 20, 16, 1) for pred in predictions.values()))
        self.assertAlmostEqual(model.calls[0]["dt_koop"], 0.05)
        self.assertEqual(model.calls[0]["rollout_type"], "physical")
        self.assertAlmostEqual(model.calls[1]["dt_koop"], model.dt)
        self.assertEqual(model.calls[1]["rollout_type"], "physical")
        self.assertAlmostEqual(model.calls[2]["dt_koop"], 0.2)
        self.assertEqual(model.calls[2]["rollout_type"], "physical")
        self.assertEqual(model.calls[3], {"rollout_type": "no_rollout"})

    def test_rollout_prediction_can_select_native_training_paths(self):
        model = _RecordingModel()
        u0 = jnp.zeros((1, 16, 1))
        t = jnp.linspace(0.1, 0.8, 8)

        predictions = predict_gukno_rollout_paths(
            model,
            u0,
            t,
            block_dt=0.8,
            path_names=("1-latent", "block-latent"),
        )

        self.assertEqual(tuple(predictions), ("1-latent", "block-latent"))
        self.assertEqual(len(model.calls), 2)
        self.assertAlmostEqual(model.calls[0]["dt_koop"], 0.1)
        self.assertEqual(model.calls[0]["rollout_type"], "physical")
        self.assertAlmostEqual(model.calls[1]["dt_koop"], 0.8)
        self.assertEqual(model.calls[1]["rollout_type"], "physical")

    def test_max_training_block_uses_only_active_paths(self):
        config = ConfigDict(
            {
                "koopman_steps": 8,
                "repeat_steps": 1,
                "rollout_paths": "8;4,4;1,1,1,1,1,1,1,1",
                "weights": {
                    "physical_prediction_loss_path_8": 0.0,
                    "koopman_prediction_loss_path_8": 0.0,
                    "physical_prediction_loss_path_4x4": 1.0,
                    "koopman_prediction_loss_path_4x4": 1.0,
                    "physical_prediction_loss_path_1x1x1x1x1x1x1x1": 2.0,
                    "koopman_prediction_loss_path_1x1x1x1x1x1x1x1": 2.0,
                },
            }
        )

        self.assertEqual(_max_training_rollout_block_steps(config), 4)

    def test_max_training_block_uses_the_largest_active_path(self):
        config = ConfigDict(
            {
                "koopman_steps": 8,
                "repeat_steps": 1,
                "rollout_paths": "8;1,1,1,1,1,1,1,1",
                "weights": {
                    "physical_prediction_loss_path_8": 1.0,
                    "koopman_prediction_loss_path_8": 1.0,
                    "physical_prediction_loss_path_1x1x1x1x1x1x1x1": 1.0,
                    "koopman_prediction_loss_path_1x1x1x1x1x1x1x1": 1.0,
                },
            }
        )

        self.assertEqual(_max_training_rollout_block_steps(config), 8)

    def test_max_training_block_supports_multiple_fixed_paths(self):
        config = ConfigDict(
            {
                "koopman_steps": 8,
                "repeat_steps": 1,
                "rollout_paths": (
                    "1,1,1,1,1,1,1,1;2,2,2,2;4,4;8"
                ),
                "weights": {
                    "physical_prediction_loss_path_1x1x1x1x1x1x1x1": 1.0,
                    "koopman_prediction_loss_path_1x1x1x1x1x1x1x1": 1.0,
                    "physical_prediction_loss_path_2x2x2x2": 1.0,
                    "koopman_prediction_loss_path_2x2x2x2": 1.0,
                    "physical_prediction_loss_path_4x4": 1.0,
                    "koopman_prediction_loss_path_4x4": 1.0,
                    "physical_prediction_loss_path_8": 1.0,
                    "koopman_prediction_loss_path_8": 1.0,
                },
            }
        )

        self.assertEqual(_max_training_rollout_block_steps(config), 8)

    def test_rollout_titles_only_appear_at_top_and_state_dt_koop(self):
        spec = ProblemSpec(
            name="test",
            spatial_dims=1,
            spatial_axes=(-2,),
            domain=(1.0,),
            train_spatial_discretization=(8,),
            train_temporal_resolution=5,
        )
        initial_state = jnp.ones((1, 8, 1))
        target = jnp.ones((1, 4, 8, 1))
        predictions = {
            name: jnp.ones((1, 4, 8, 1))
            for name in ("block-latent", "1-latent")
        }

        fig = plot_predictions(
            spec,
            jnp.linspace(0.25, 1.0, 4),
            target,
            predictions,
            plot_type="trajectory",
            initial_state=initial_state,
            column_titles=_rollout_plot_titles(3),
        )

        self.assertEqual(fig.axes[0].get_title(), "Target")
        self.assertEqual(
            [axis.get_title() for axis in fig.axes[1:3]],
            list(_rollout_plot_titles(3).values()),
        )
        self.assertTrue(
            all(not axis.get_title() for axis in fig.axes[3:9])
        )
        self.assertTrue(
            all("dt_koop" in axis.get_title() for axis in fig.axes[1:3])
        )
        self.assertEqual(
            [text.get_text() for text in fig.axes[3].texts],
            [r"$|\mathrm{error}|$"],
        )

    def test_2d_rollout_figure_uses_final_state_and_metric_row(self):
        spec = ProblemSpec(
            name="test",
            spatial_dims=2,
            spatial_axes=(-3, -2),
            domain=(1.0, 1.0),
            train_spatial_discretization=(4, 4),
            train_temporal_resolution=5,
        )
        initial_state = jnp.ones((1, 4, 4, 1))
        target = jnp.ones((1, 4, 4, 4, 1))
        predictions = {
            "1-latent": jnp.full((1, 8, 8, 8, 1), 1.1),
        }

        fig = plot_predictions(
            spec,
            jnp.linspace(0.125, 1.0, 8),
            target,
            predictions,
            plot_type="final_prediction",
            initial_state=initial_state,
            column_titles={"1-latent": "1-latent\ndt_koop = dt/2"},
        )

        self.assertEqual(fig.axes[0].images[0].get_array().shape, (4, 4))
        self.assertEqual(fig.axes[1].images[0].get_array().shape, (8, 8))
        self.assertEqual(fig.axes[3].images[0].get_array().shape, (4, 4))
        self.assertEqual(
            fig.axes[1].get_title(),
            "1-latent\ndt_koop = dt/2",
        )
        self.assertEqual(
            [text.get_text() for text in fig.axes[2].texts],
            [r"$|\mathrm{error}|$"],
        )
        self.assertEqual(len(fig.axes[5].lines), 4)
        self.assertIsNotNone(fig.axes[4].get_legend())

    def test_final_plot_keeps_fine_prediction_and_downsamples_only_error(self):
        spec = ProblemSpec(
            name="test",
            spatial_dims=1,
            spatial_axes=(-2,),
            domain=(2.0 * float(jnp.pi),),
            train_spatial_discretization=(8,),
            train_temporal_resolution=5,
        )
        coarse_x = jnp.linspace(0.0, 2.0 * jnp.pi, 8, endpoint=False)
        fine_x = jnp.linspace(0.0, 2.0 * jnp.pi, 16, endpoint=False)
        target = jnp.sin(coarse_x)[None, None, :, None]
        prediction = jnp.sin(fine_x)[None, None, :, None]

        fig = plot_predictions(
            spec,
            jnp.asarray([1.0]),
            target,
            {"fine": prediction},
            plot_type="final_prediction",
        )

        prediction_line = fig.axes[1].lines[1]
        error_line = fig.axes[3].lines[0]
        self.assertEqual(len(prediction_line.get_xdata()), 16)
        self.assertEqual(len(error_line.get_xdata()), 8)
        self.assertTrue(jnp.allclose(error_line.get_ydata(), 0.0, atol=1e-6))

    def test_trajectory_heatmap_downsamples_only_error(self):
        spec = ProblemSpec(
            name="test",
            spatial_dims=1,
            spatial_axes=(-2,),
            domain=(2.0 * float(jnp.pi),),
            train_spatial_discretization=(8,),
            train_temporal_resolution=5,
        )
        coarse_x = jnp.linspace(0.0, 2.0 * jnp.pi, 8, endpoint=False)
        fine_x = jnp.linspace(0.0, 2.0 * jnp.pi, 16, endpoint=False)
        coarse_t = jnp.linspace(0.25, 1.0, 4)
        fine_t = jnp.linspace(0.125, 1.0, 8)
        target_values = jnp.sin(coarse_x[None, :] - coarse_t[:, None])
        prediction_values = jnp.sin(fine_x[None, :] - fine_t[:, None])
        target = target_values[None, :, :, None]
        prediction = prediction_values[None, :, :, None]

        fig = plot_predictions(
            spec,
            fine_t,
            target,
            {"fine": prediction},
            plot_type="trajectory",
        )

        prediction_heatmap = fig.axes[1].images[0].get_array()
        error_heatmap = fig.axes[3].images[0].get_array()
        self.assertEqual(prediction_heatmap.shape, (16, 8))
        self.assertEqual(error_heatmap.shape, (8, 4))
        self.assertTrue(
            np.allclose(np.ma.filled(error_heatmap, np.nan), 0.0, atol=1e-6)
        )

    def test_error_heatmaps_use_best_path_maximum_on_log_scale(self):
        spec = ProblemSpec(
            name="test",
            spatial_dims=1,
            spatial_axes=(-2,),
            domain=(1.0,),
            train_spatial_discretization=(8,),
            train_temporal_resolution=5,
        )
        target = jnp.zeros((1, 4, 8, 1))
        predictions = {
            "best": jnp.full((1, 8, 16, 1), 0.5),
            "worse": jnp.full((1, 8, 16, 1), 2.0),
        }

        fig = plot_predictions(
            spec,
            jnp.linspace(0.125, 1.0, 8),
            target,
            predictions,
            plot_type="trajectory",
        )

        best_norm = fig.axes[4].images[0].norm
        worse_norm = fig.axes[5].images[0].norm
        self.assertIsInstance(best_norm, LogNorm)
        self.assertIs(best_norm, worse_norm)
        self.assertAlmostEqual(best_norm.vmax, 0.5)

    def test_metric_line_plots_include_field_and_conserved_errors(self):
        def mass(u, dx=1.0, axes=(-2,)):
            return jnp.sum(u.real, axis=axes) * dx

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
        initial_state = jnp.ones((1, 8, 1))
        target = jnp.ones((1, 4, 8, 1))
        prediction = jnp.full((1, 8, 16, 1), 1.1)

        fig = plot_predictions(
            spec,
            jnp.linspace(0.125, 1.0, 8),
            target,
            {"fine": prediction},
            plot_type="trajectory",
            initial_state=initial_state,
        )

        metric_axis = fig.axes[5]
        labels = {line.get_label() for line in metric_axis.lines}
        self.assertEqual(metric_axis.get_yscale(), "log")
        self.assertIn(r"$L^2$", labels)
        self.assertIn(r"$H^1$", labels)
        self.assertIn(r"$\mathcal{M}$", labels)
        self.assertEqual(len(labels), 5)
        self.assertIsNotNone(fig.axes[4].get_legend())
        self.assertIsNone(metric_axis.get_legend())

    def test_gukno_configs_keep_training_grid_cadence_for_coarse_eval(self):
        from configs.gukno import get_config as get_gukno_config

        for get_config in (
            get_gukno_config,
        ):
            config = get_config()
            self.assertEqual(config.loss_fn.eval_koopman_steps, 1)
            self.assertEqual(
                config.evaluation.preferred_rollout_path,
                "block-latent",
            )


if __name__ == "__main__":
    unittest.main()
