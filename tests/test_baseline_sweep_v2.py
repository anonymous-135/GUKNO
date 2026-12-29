"""Baseline sweep protocol v2: short rounds, top-2 confirmation, k = 4, restart ramp."""

import importlib.util
import json
from pathlib import Path
import sys

import pytest

from examples.utils.problem_specs import get_problem_spec
from examples.utils.training import parse_train_args, prepare_config

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("baseline_sweep_v2", ROOT / "scripts" / "baseline_sweep.py")
sweep = importlib.util.module_from_spec(_spec)
sys.modules["baseline_sweep_v2"] = sweep
_spec.loader.exec_module(sweep)


@pytest.fixture
def v2(tmp_path, monkeypatch):
    for name in ("LOGS", "MARKERS", "CLAIMS"):
        path = tmp_path / name.lower()
        path.mkdir()
        monkeypatch.setattr(sweep, name, path)
    monkeypatch.setattr(sweep, "PROTOCOL", "v2")


def _finish(job, l2):
    (sweep.MARKERS / f"{job.name}.done").touch()
    (sweep.LOGS / f"{job.name}.jsonl").write_text(
        json.dumps({"event": "final_evaluation", "metrics": {"l2": l2}}) + "\n")


def test_short_fno_jobs_use_k4_the_ramp_and_the_short_budget(v2):
    pending, _, _ = sweep.progress("fno_stepper")
    assert len(pending) == 20 and {j.round for j in pending} == {"lr"}
    assert all(j.short and j.name.startswith("bs_fno_stepper_") and "_v2short_" in j.name for j in pending)
    job = pending[0]
    stages = sweep.stages(job)
    assert [(s.horizon, s.end_step) for s in stages] == [(8, 10_000), (16, 20_000)]
    for stage in stages:
        args, config = parse_train_args(sweep.stage_args(job, stage))
        prepare_config(config, args, get_problem_spec(job.problem))
        assert config.loss_fn.koopman_steps == stage.horizon
        assert config.loss_fn.backprop_steps == 4
        assert config.optim.cosine_restart_warmup_steps == 1000
        assert config.optim.cosine_restart_steps == "10000,20000"
    labels = {j.label for j in pending}
    assert labels == {f"{o}_lr{lr}" for o in ("adamw", "muon") for lr in ("1e-4", "3e-4", "1e-3", "3e-3", "1e-2")}


def test_rounds_confirm_the_stable_hnko_candidates_at_full_length(v2):
    model = "hnko"
    short = {"adamw_lr3e-4": (0.02, 0.01), "adamw_lr1e-3": (0.015, 0.012)}
    pending, _, _ = sweep.progress(model)
    for job in pending:
        _finish(job, short.get(job.label, (0.05, 0.05))[job.problem == "nls"])
    pending, _, _ = sweep.progress(model)  # size: the lr winner at 4x
    assert {j.label for j in pending} == {"adamw_lr1e-3_x4"}
    for job in pending:
        _finish(job, 0.04)
    pending, _, _ = sweep.progress(model)  # arch: six layers or a larger latent space
    assert {j.label for j in pending} == {"adamw_lr1e-3_layers6", "adamw_lr1e-3_koopman500"}
    for job in pending:
        _finish(job, 0.05)
    pending, _, _ = sweep.progress(model)  # extra: HNKO without input noise
    assert {j.label for j in pending} == {"adamw_lr1e-3_noise0"}
    for job in pending:
        _finish(job, 0.06)
    pending, selected, tables = sweep.progress(model)
    assert selected is None and {j.round for j in pending} == {"confirm"}
    assert {j.label for j in pending} == set(sweep.V2_HNKO_CONFIRM)
    assert all(j.select_on_prediction for j in pending)
    assert not any(j.short for j in pending)
    assert [(s.horizon, s.end_step) for s in sweep.stages(pending[0])][-1] == (64, 40_000)
    # At full length the order flips: adamw 3e-4 is selected.
    for job in pending:
        _finish(job, 0.01 if job.label == "adamw_lr3e-4" else 0.02)
    pending, selected, tables = sweep.progress(model)
    assert selected[0] == "adamw_lr3e-4" and "confirm" in tables
    # The confirm runs are seed 0 of the finals on KdV and NLS.
    assert sorted((j.problem, j.seed) for j in pending) == sorted(
        [("zk", 0)] + [(p, s) for p in ("kdv", "nls", "zk") for s in (1, 2)])
    assert any("selected: adamw_lr3e-4" in line for line in sweep.report_lines((model,)))


@pytest.mark.parametrize("model", ("fno_stepper", "hnko"))
def test_architecture_options_parse(model):
    for label, overrides in sweep.V2_ARCH[model].items():
        job = sweep.Job(model, "zk", 0, label, overrides, short=True, protocol="v2")
        args, config = parse_train_args(sweep.stage_args(job, sweep.stages(job)[0]))
        prepare_config(config, args, get_problem_spec("zk"))
        key, value = overrides[0].split(".")[-1], int(overrides[1])
        assert getattr(config.arch, key) == value


def test_v1_names_and_selection_are_unchanged():
    assert sweep.PROTOCOL == "v1"
    assert sweep.Job("hnko", "kdv", 0, "adamw_lr3e-4", ()).name == "bs_hnko_kdv_adamw_lr3e-4_s0"
