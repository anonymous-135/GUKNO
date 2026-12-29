"""Decisions of 2026-12-08: the final GUKNO recipe and the v2 baseline additions."""

import importlib.util
from pathlib import Path
import sys

import pytest

from examples.utils.problem_specs import get_problem_spec
from examples.utils.training import parse_train_args, prepare_config
from gukno.training.default_curriculum import CurriculumRequest, curriculum_stages, stage_args

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("baseline_sweep_recipe", ROOT / "scripts" / "baseline_sweep.py")
sweep = importlib.util.module_from_spec(_spec)
sys.modules["baseline_sweep_recipe"] = sweep
_spec.loader.exec_module(sweep)


@pytest.mark.parametrize("problem", ("kdv", "nls", "zk"))
def test_default_curriculum_is_the_final_recipe(problem):
    request = CurriculumRequest(problem=problem, seeds=(0,), gpus=("0",), project_root=Path.cwd())
    assert request.num_steps == 40_000
    for stage in curriculum_stages(problem, request.num_steps):
        args, config = parse_train_args(stage_args(request, "test", stage, 0))
        prepare_config(config, args, get_problem_spec(problem))
        assert config.optim.cosine_restart_warmup_steps == 1000
        assert config.loss_fn.physical_prediction_weight == pytest.approx(30.0)
        assert config.loss_fn.backprop_steps == 16
        ae = config.arch.autoencoder_args
        assert (ae.channel_lift, ae.num_layers, ae.coupling_type) == ("zero_pad", 6, "cross_band_additive")


def test_eno_v2_uses_the_koopman_block_and_the_shared_grid(tmp_path, monkeypatch):
    for name in ("LOGS", "MARKERS", "CLAIMS"):
        (tmp_path / name).mkdir()
        monkeypatch.setattr(sweep, name, tmp_path / name)
    monkeypatch.setattr(sweep, "PROTOCOL", "v2")
    pending, _, _ = sweep.progress("eno")
    assert len(pending) == 20 and all(j.short for j in pending)
    job = next(j for j in pending if j.label == "muon_lr3e-3")
    stages = sweep.stages(job)
    # 32-step windows (owner, 2026-12-15): every short stage covers one window.
    assert [s.horizon for s in stages] == [32, 32]
    for stage in stages:
        args, config = parse_train_args(sweep.stage_args(job, stage))
        prepare_config(config, args, get_problem_spec(job.problem))
        assert config.arch.time_window_steps == 32
        assert config.loss_fn.rollout_steps == stage.horizon
        assert config.optim.operator_learning_rate == pytest.approx(3e-3)
        assert config.optim.energy_learning_rate == pytest.approx(1e-3)
    assert "fullwindow" not in sweep.V2_EXTRA["eno"]


@pytest.mark.parametrize("model", ("fno_stepper", "hnko"))
def test_v2_zk_finals_get_the_zk_curriculum(model):
    job = sweep.Job(model, "zk", 1, "x", (), protocol="v2")
    # GUKNO's ZK curriculum (2026-12-08): 20k steps at horizons 8 and 16.
    assert [(s.horizon, s.end_step) for s in sweep.stages(job)] == [
        (8, 10_000), (16, 20_000)]


def test_gradient_blocks_set_the_window_per_stage():
    request = CurriculumRequest(problem="kdv", seeds=(0,), gpus=("0",), project_root=Path.cwd(),
                                gradient_blocks=(1, 2, 3, 4))
    windows = []
    for stage in curriculum_stages("kdv", request.num_steps):
        args, config = parse_train_args(stage_args(request, "test", stage, 0))
        prepare_config(config, args, get_problem_spec("kdv"))
        windows.append(config.loss_fn.backprop_steps)
    assert windows == [4, 8, 12, 16]
    with pytest.raises(ValueError, match="four positive"):
        stage_args(CurriculumRequest(problem="kdv", seeds=(0,), gpus=("0",), gradient_blocks=(1, 2)),
                   "test", curriculum_stages("kdv", 40_000)[0], 0)
