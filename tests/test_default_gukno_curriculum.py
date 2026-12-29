from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest import mock

import jax.numpy as jnp
import pytest

from examples.utils.problem_specs import get_problem_spec
from examples.utils.training import make_dataloaders_fn, parse_train_args, prepare_config
from gukno.cli_shortcuts import _maybe_run_default_curriculum
from gukno.training.default_curriculum import (
    RECIPE_VERSION,
    CurriculumRequest,
    _signature,
    curriculum_stages,
    stage_args,
)
from gukno.training.early_stopping import EarlyStoppingTracker
from gukno.utils.train_eval_fns import SampleWeightedAverage


def test_curriculum_cli_parent_does_not_initialize_jax():
    project_root = Path(__file__).resolve().parents[1]
    script = """
import sys
from unittest import mock

from gukno.cli_shortcuts import _run_problem

with mock.patch(
    "gukno.training.default_curriculum.run_default_curriculum",
    return_value=0,
):
    result = _run_problem("kdv", ["gukno", "--gpu", "1"])

if "jax" in sys.modules:
    raise AssertionError("curriculum launcher imported JAX in the parent process")
if result != 0:
    raise AssertionError(f"curriculum launcher returned {result}")
"""
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=project_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr


@pytest.mark.parametrize(
    ("problem", "final_horizon", "batch_size", "grad_accum"),
    (("kdv", 64, 32, 1), ("nls", 64, 32, 1), ("zk", 32, 8, 4)),
)
def test_default_curriculum_recipe(problem, final_horizon, batch_size, grad_accum):
    request = CurriculumRequest(
        problem=problem,
        seeds=(0,),
        gpus=("0",),
        project_root=Path.cwd(),
    )
    stages = curriculum_stages(problem, 100_000)
    assert tuple(stage.horizon for stage in stages) == (8, 16, 32, final_horizon)
    assert tuple(stage.end_step for stage in stages) == (10_000, 20_000, 30_000, 100_000)
    assert tuple(stage.gradient_window for stage in stages) == (4, 4, 4, 8)

    for stage in stages:
        args, config = parse_train_args(stage_args(request, "test", stage, 0))
        prepare_config(config, args, get_problem_spec(problem))
        assert config.loss_fn.koopman_steps == 4
        assert config.loss_fn.repeat_steps == stage.horizon // 4
        assert config.loss_fn.backprop_steps == 16  # 4 Koopman blocks in every stage
        assert config.loss_fn.truncate_rollout_boundaries is False
        assert config.dataloader.num_steps == stage.horizon
        assert config.dataloader.batch_size == batch_size
        assert config.dataloader.validation_batch_size == batch_size
        assert config.dataloader.validation_seed == 0
        assert config.dataloader.validation_drop_remainder is False
        assert config.optim.grad_accum_steps == grad_accum
        assert config.optim.lr_schedule == "cosine_warm_restarts"
        assert config.optim.learning_rate == pytest.approx(3e-3)
        assert config.optim.autoencoder_learning_rate == pytest.approx(9e-4)
        assert config.optim.stiefel_learning_rate == pytest.approx(1e-4)
        assert config.optim.cosine_restart_steps == "10000,20000,30000,40000"  # default 40k steps
        assert config.optim.cosine_alpha == pytest.approx(0.001)
        assert config.loss_fn.gram_regularizer == "none"
        assert config.loss_fn.gram_regularizer_weight == pytest.approx(0.0)
        assert config.gram_calibration.enabled is True
        assert config.gram_calibration.condition_max == pytest.approx(10.0)
        assert config.arch.gram_trainable is False
        assert config.loss_fn.koopman_ema_decay == pytest.approx(0.999)
        assert config.arch.eigval_refresh_mode == "trajectory"
        assert config.arch.eigval_context_mode == "invariants"
        assert config.training.early_stopping_enabled is (stage.index == 3)
        assert config.training.validate_at_start is (stage.index == 3)


def test_curriculum_signature_versions_optimizer_recipe():
    request = CurriculumRequest(
        problem="zk",
        seeds=(0,),
        gpus=("0",),
        project_root=Path.cwd(),
    )
    assert _signature(request)["recipe_version"] == RECIPE_VERSION


@pytest.mark.parametrize(
    ("problem", "batch_size", "grad_accum"),
    (("kdv", 32, 1), ("nls", 32, 1), ("zk", 8, 4)),
)
def test_single_stage_gukno_uses_safe_physical_batch(
    problem,
    batch_size,
    grad_accum,
):
    args, config = parse_train_args(
        ["--problem", problem, "--model", "gukno"]
    )
    prepare_config(config, args, get_problem_spec(problem))
    assert config.dataloader.batch_size == batch_size
    assert config.optim.grad_accum_steps == grad_accum


def test_early_stopping_tracks_exact_best_separately_from_patience():
    tracker = EarlyStoppingTracker(
        start_step=30_000,
        patience_steps=10_000,
        min_relative_delta=0.001,
    )
    assert tracker.observe(1.0, 30_000) == (True, False)
    # Strictly better values remain the artifact-selection best, but these
    # sub-threshold gains do not reset patience.
    assert tracker.observe(0.9995, 31_000) == (True, False)
    assert tracker.reference_value == pytest.approx(1.0)
    assert tracker.best_value == pytest.approx(0.9995)
    assert tracker.observe(0.9994, 40_000) == (True, True)

    restored = EarlyStoppingTracker.from_state_dict(tracker.state_dict())
    assert restored == tracker


def test_sample_weighted_validation_average():
    metric = SampleWeightedAverage("loss")
    metric.update(loss=jnp.asarray(2.0), sample_count=8)
    metric.update(loss=jnp.asarray(4.0), sample_count=2)
    assert float(metric.compute()) == pytest.approx(2.4)


def test_validation_loader_uses_fixed_seed_and_keeps_every_sample():
    calls = []

    def loader(**kwargs):
        calls.append(kwargs)
        return kwargs

    config = SimpleNamespace(
        seed=17,
        dataloader=SimpleNamespace(
            batch_size=8,
            validation_batch_size=4,
            validation_seed=0,
            validation_drop_remainder=False,
            num_steps=8,
        ),
    )
    problem = SimpleNamespace(
        dataloaders_module=SimpleNamespace(get_dataloaders=loader)
    )
    train, validation = make_dataloaders_fn(problem, "gukno")(config)
    assert train["seed"] == 17
    assert train["batch_size"] == 8
    assert validation["seed"] == 0
    assert validation["batch_size"] == 4
    assert validation["drop_remainder"] is False


def test_shortcut_interprets_seeds_as_a_count_and_distributes_gpus():
    captured = []
    with mock.patch(
        "gukno.training.default_curriculum.run_default_curriculum",
        side_effect=lambda request: captured.append(request) or 0,
    ):
        result = _maybe_run_default_curriculum(
            "nls",
            "gukno",
            ["--seeds", "5", "--gpus", "0,2", "--num_steps", "50000"],
        )
    assert result == 0
    assert captured[0].seeds == (0, 1, 2, 3, 4)
    assert captured[0].gpus == ("0", "2")
    assert captured[0].num_steps == 50_000


def test_single_stage_bypasses_default_curriculum():
    args = ["--single-stage", "--num_steps", "5"]
    assert _maybe_run_default_curriculum("zk", "gukno", args) is None
    assert args == ["--num_steps", "5"]
