from pathlib import Path
from unittest import mock

import pytest

from examples.utils.problem_specs import get_problem_spec
from examples.utils.training import parse_train_args, prepare_config
from gukno.cli_shortcuts import _maybe_run_default_curriculum
from gukno.training.default_curriculum import (
    CurriculumRequest,
    _signature,
    curriculum_stages,
    stage_args,
)


@pytest.mark.parametrize("block", (2, 8))
def test_rollout_block_sets_paths_window_and_selection_metric(block):
    request = CurriculumRequest(
        problem="kdv", seeds=(0,), gpus=("0",), project_root=Path.cwd(),
        rollout_block=block,
    )
    for stage in curriculum_stages("kdv", 40_000):
        args, config = parse_train_args(stage_args(request, "test", stage, 0))
        prepare_config(config, args, get_problem_spec("kdv"))
        repeats = stage.horizon // block
        assert config.loss_fn.koopman_steps == block
        assert config.loss_fn.repeat_steps == repeats
        assert config.loss_fn.backprop_steps == max(stage.gradient_window, block)
        assert config.dataloader.num_steps == stage.horizon
        label = "x".join([str(block)] * repeats)
        assert config.training.best_model_metric == f"val/physical_prediction_loss_path_{label}"
        assert f"physical_prediction_loss_path_{label}" in config.loss_fn.weights


def test_default_block_keeps_the_old_signature():
    request = CurriculumRequest(problem="kdv", seeds=(0,), gpus=("0",), project_root=Path.cwd())
    assert "rollout_block" not in _signature(request)
    changed = CurriculumRequest(
        problem="kdv", seeds=(0,), gpus=("0",), project_root=Path.cwd(), rollout_block=8
    )
    assert _signature(changed)["rollout_block"] == 8


def test_shortcut_parses_rollout_block():
    captured = []
    with mock.patch(
        "gukno.training.default_curriculum.run_default_curriculum",
        side_effect=lambda request: captured.append(request) or 0,
    ):
        assert _maybe_run_default_curriculum("kdv", "gukno", ["--rollout_block", "8"]) == 0
        assert _maybe_run_default_curriculum("kdv", "gukno", ["--rollout_block", "3"]) == 2
    assert captured[0].rollout_block == 8
    assert "--rollout_block" not in captured[0].extra_args
