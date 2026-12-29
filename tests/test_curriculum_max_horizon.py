"""A curriculum capped at a horizon (ZK at 16: the full 40k curriculum takes 30-40 h)."""

from pathlib import Path

import pytest

from examples.utils.problem_specs import get_problem_spec
from examples.utils.training import parse_train_args, prepare_config
from gukno.cli_shortcuts import _maybe_run_default_curriculum
from gukno.training import default_curriculum
from gukno.training.default_curriculum import (
    CurriculumRequest, _signature, curriculum_stages, stage_args)


def _request(**kw):
    return CurriculumRequest(problem="zk", seeds=(0,), gpus=("0",), project_root=Path.cwd(), **kw)


def _config(request, stage):
    args, config = parse_train_args(stage_args(request, "test", stage, 0))
    prepare_config(config, args, get_problem_spec(request.problem))
    return config


def test_zk_stops_at_horizon_16_after_20k_steps():
    stages = curriculum_stages("zk", 20_000, max_horizon=16)
    assert [(s.index, s.horizon, s.end_step, s.gradient_window) for s in stages] == [
        (0, 8, 10_000, 4), (1, 16, 20_000, 4)]
    request = _request(num_steps=20_000, max_horizon=16)
    first, final = (_config(request, s) for s in stages)
    assert first.training.early_stopping_enabled is False
    assert final.training.early_stopping_enabled is True
    assert final.training.validate_at_start is True
    assert final.training.early_stopping_start_step == 18_000
    assert final.optim.cosine_restart_steps == "10000,20000"
    assert final.dataloader.num_steps == 16
    assert (final.dataloader.batch_size, final.optim.grad_accum_steps) == (8, 4)


def test_capped_stages_train_like_the_full_curriculum():
    """Up to the cap the training is the same (learning rate included)."""
    capped = _request(num_steps=20_000, max_horizon=16)
    full = _request(num_steps=40_000)
    for stage_capped, stage_full in zip(curriculum_stages("zk", 20_000, 16), curriculum_stages("zk", 40_000)):
        a, b = _config(capped, stage_capped), _config(full, stage_full)
        assert stage_capped == stage_full
        assert a.loss_fn == b.loss_fn
        assert a.optim.learning_rate == b.optim.learning_rate


def test_no_cap_keeps_the_default_curriculum_and_signature():
    assert curriculum_stages("zk", 40_000, None) == curriculum_stages("zk", 40_000)
    assert curriculum_stages("kdv", 40_000, 64) == curriculum_stages("kdv", 40_000)
    assert "max_horizon" not in _signature(_request(num_steps=40_000))
    assert _signature(_request(num_steps=20_000, max_horizon=16))["max_horizon"] == 16


@pytest.mark.parametrize(("horizon", "steps"), ((12, 20_000), (16, 20_000 - 10_000)))
def test_invalid_caps_are_rejected(horizon, steps):
    with pytest.raises(ValueError):
        curriculum_stages("zk", steps, max_horizon=horizon)


def test_cli_passes_the_cap(monkeypatch):
    seen = {}
    monkeypatch.setattr(default_curriculum, "run_default_curriculum",
                        lambda request: seen.setdefault("request", request) and 0)
    _maybe_run_default_curriculum("zk", "gukno", ["--num_steps", "20000", "--max_horizon", "16"])
    assert seen["request"].max_horizon == 16
    assert seen["request"].num_steps == 20_000
    assert "--max_horizon" not in seen["request"].extra_args
