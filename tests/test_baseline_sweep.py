"""The baseline sweep: GUKNO's curriculum for FNO and HNKO, selection rounds."""

import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

from examples.utils.problem_specs import get_problem_spec
from examples.utils.training import parse_train_args, prepare_config

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("baseline_sweep", ROOT / "scripts" / "baseline_sweep.py")
sweep = importlib.util.module_from_spec(_spec)
sys.modules["baseline_sweep"] = sweep  # dataclasses look the module up
_spec.loader.exec_module(sweep)


def _config(job, stage):
    args, config = parse_train_args(sweep.stage_args(job, stage))
    prepare_config(config, args, get_problem_spec(job.problem))
    return config


@pytest.mark.parametrize("problem", ("kdv", "zk"))
@pytest.mark.parametrize("model", ("fno_stepper", "hnko"))
def test_rollout_baselines_follow_the_gukno_curriculum(model, problem):
    job = sweep.Job(model, problem, 0, "t", ())
    stages = sweep.stages(job)
    expected = {"kdv": [(8, 10_000), (16, 20_000), (32, 30_000), (64, 40_000)],
                "zk": [(8, 10_000), (16, 20_000)]}[problem]
    assert [(s.horizon, s.end_step) for s in stages] == expected
    restarts = ",".join(str(end) for _, end in expected)
    scopes = set()
    for stage in stages:
        config = _config(job, stage)
        final = stage is stages[-1]
        assert config.num_steps == stage.end_step
        assert config.dataloader.num_steps == stage.horizon
        assert config.optim.lr_schedule == "cosine_warm_restarts"
        assert config.optim.cosine_restart_steps == restarts
        assert config.training.early_stopping_enabled is final
        assert config.training.validate_at_start is final
        assert config.dataloader.validation_seed == 0
        scopes.add(config.training.best_model_scope)
        if model == "fno_stepper":
            assert config.loss_fn.koopman_steps == stage.horizon
            assert config.loss_fn.backprop_steps == stage.gradient_window
            assert config.arch.spectral_conv_type == "factorized"
        else:
            assert (config.loss_fn.koopman_steps, config.loss_fn.repeat_steps) == (stage.horizon, 1)
    assert len(scopes) == len(stages)
    if problem == "zk":  # the problem's batch cap still applies
        assert (config.dataloader.batch_size, config.optim.grad_accum_steps) == (8, 4)


def test_eno_and_the_single_stage_fallback_train_in_one_stage():
    for job in (sweep.Job("eno", "nls", 0, "t", ()),
                sweep.Job("fno_stepper", "kdv", 0, "t", (), curriculum=False)):
        (stage,) = sweep.stages(job)
        config = _config(job, stage)
        assert config.num_steps == 40_000
        assert config.optim.cosine_restart_steps == "40000"
        assert config.training.early_stopping_enabled is True
        assert config.training.early_stopping_start_step == 32_000
        assert config.training.validate_at_start is False
    assert config.dataloader.num_steps == 8


def test_each_learning_rate_grid_contains_the_model_default():
    from configs import eno, fno_stepper, hnko

    fno, hn, en = fno_stepper.get_config(), hnko.get_config(), eno.get_config()
    assert f"{fno.optim.optimizer}_lr{fno.optim.learning_rate:.0e}".replace("e-0", "e-") in sweep.LR_GRID["fno_stepper"]
    assert f"{hn.optim.optimizer}_lr{hn.optim.learning_rate:.0e}".replace("e-0", "e-") in sweep.LR_GRID["hnko"]
    assert f"{en.optim.eno_optimizer}_lrx1" in sweep.LR_GRID["eno"]
    assert (en.optim.operator_learning_rate, en.optim.energy_learning_rate) == (3e-4, 1e-4)


def _finish(job, l2):
    (sweep.MARKERS / f"{job.name}.done").touch()
    (sweep.LOGS / f"{job.name}.jsonl").write_text(
        json.dumps({"event": "final_evaluation", "metrics": {"l2": l2}}) + "\n")


def test_rounds_select_one_configuration_for_all_pdes(tmp_path, monkeypatch):
    for name in ("LOGS", "MARKERS", "CLAIMS"):
        path = tmp_path / name.lower()
        path.mkdir()
        monkeypatch.setattr(sweep, name, path)
    model = "hnko"
    pending, selected, _ = sweep.progress(model)
    assert {j.round for j in pending} == {"lr"} and len(pending) == 20
    # muon 1e-4 is best on KdV, adamw 3e-4 on NLS; muon 1e-4 is better overall.
    for job in pending:
        l2 = {("muon_lr1e-4", "kdv"): 0.01, ("muon_lr1e-4", "nls"): 0.011,
              ("adamw_lr3e-4", "kdv"): 0.02, ("adamw_lr3e-4", "nls"): 0.01}.get(
                  (job.label, job.problem), 0.05)
        _finish(job, l2 if job.label != "adamw_lr1e-3" else float("nan"))
    pending, selected, tables = sweep.progress(model)
    assert tables["lr"]["muon_lr1e-4"] == pytest.approx((1 + 1.1) / 2)
    assert math.isinf(tables["lr"]["adamw_lr1e-3"])
    assert [j.label for j in pending] == ["muon_lr1e-4_x4"] * 2
    for job in pending:  # the larger model is worse: the winner stays
        _finish(job, 0.03)
    pending, _, _ = sweep.progress(model)
    assert [j.label for j in pending] == ["muon_lr1e-4_noise0"] * 2
    for job in pending:
        _finish(job, 0.005)
    pending, _, _ = sweep.progress(model)
    assert [(j.label, j.curriculum) for j in pending] == [("muon_lr1e-4_noise0_single", False)] * 2
    for job in pending:
        _finish(job, 0.02)
    pending, selected, _ = sweep.progress(model)
    assert selected[0] == "muon_lr1e-4_noise0"
    # Seed 0 on KdV and NLS is reused; ZK and the other seeds remain.
    assert sorted((j.problem, j.seed) for j in pending) == sorted(
        [("zk", 0)] + [(p, s) for p in ("kdv", "nls", "zk") for s in (1, 2)])
    assert all(j.overrides == ("--optim.optimizer", "muon", "--optim.learning_rate", "1e-4",
                               "--dataloader.noise", "0.0") for j in pending)


@pytest.mark.parametrize("second_scope", ("s0", "s1"))
def test_a_new_stage_restarts_the_best_model_search(tmp_path, second_scope):
    """Two short FNO stages on CPU: one-step rollouts, then two updates at
    horizon 8, whose loss stays above the first stage's best. The second stage
    resumes the checkpoint; with a new scope it selects its best model on its
    own horizon, with the same scope it keeps the first stage's."""
    run = f"zz_test_baseline_sweep_scope_{second_scope}"
    summary = tmp_path / "summary.jsonl"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "JAX_PLATFORMS": "cpu",
           "GUKNO_RUN_SUMMARY_PATH": str(summary)}
    common = ["--problem", "kdv", "--model", "fno_stepper", "--run_name", run,
              "--checkpoint_dir", str(tmp_path / "ckpt"), "--wandb.enabled", "false",
              "--arch.hidden_dim", "8", "--arch.modes", "4", "--training.log_every_steps", "2",
              "--optim.lr_schedule", "cosine_warm_restarts", "--optim.cosine_restart_steps", "40,42",
              "--optim.warmup_steps", "0", "--optim.learning_rate", "3e-3",
              "--dataloader.validation_seed", "0", "--pickle", "false"]
    try:
        for steps, horizon, scope, at_start in ((40, 1, "s0", "false"),
                                                (42, 8, second_scope, "true")):
            subprocess.run(
                [sys.executable, "examples/train.py", *common, "--num_steps", str(steps),
                 "--loss_fn.koopman_steps", str(horizon), "--loss_fn.backprop_steps", "1",
                 "--training.best_model_scope", scope, "--training.validate_at_start", at_start],
                cwd=ROOT, env=env, check=True, capture_output=True, timeout=900)
    finally:
        for path in (ROOT / "models").glob(f"*{run}*"):
            path.unlink()
    records = [json.loads(line) for line in summary.read_text().splitlines()]
    starts = [r["start_step"] for r in records if r["event"] == "training_metadata"]
    finished = [r for r in records if r["event"] == "training_finished"]
    assert starts == [0, 40]
    first, second = (r["best_model_metric_value"] for r in finished)
    if second_scope == "s0":
        assert second == first and finished[-1]["best_model_step"] == finished[0]["best_model_step"]
    else:
        assert second > first  # a horizon-8 loss
        assert finished[-1]["best_model_step"] >= 40


def _isolate(tmp_path, monkeypatch):
    for name in ("LOGS", "MARKERS", "CLAIMS"):
        path = tmp_path / name.lower()
        path.mkdir()
        monkeypatch.setattr(sweep, name, path)
    monkeypatch.setattr(sweep, "STATUS", tmp_path / "status.log")
    monkeypatch.setattr(sweep.time, "sleep", lambda _: None)


@pytest.mark.parametrize(("output", "code", "expected"), (
    ("ERROR: NaN detected in validation metrics at step 11000.", 1, "diverged"),
    ("Segmentation fault", -11, "error"),
    ("RESOURCE_EXHAUSTED: Out of memory", 1, "error"),
    ("", "timeout", "error"),
))
def test_only_a_divergence_counts_as_a_result(tmp_path, monkeypatch, output, code, expected):
    _isolate(tmp_path, monkeypatch)
    job = sweep.Job("hnko", "kdv", 0, "t", ())

    def fake_stage(job, stage, gpu, timeout):
        with (sweep.LOGS / f"{job.name}.log").open("a") as log:
            log.write(output + "\n")
        return code

    monkeypatch.setattr(sweep, "run_stage", fake_stage)
    assert sweep.run_job(job, 0, 3600) == expected


def test_crashed_jobs_are_retried_then_held_and_block_their_round(tmp_path, monkeypatch):
    _isolate(tmp_path, monkeypatch)
    calls = []

    def fake_job(job, gpu, timeout):
        calls.append(job.name)
        if job.label == "muon_lr1e-5":
            return "error"
        _finish(job, 0.01 if job.problem == "kdv" else 0.02)
        return "done"

    monkeypatch.setattr(sweep, "run_job", fake_job)
    sweep.worker(("hnko",), 0, 3600)
    crashed = [n for n in calls if "muon_lr1e-5" in n]
    assert len(crashed) == 2 * sweep.MAX_ERRORS  # KdV and NLS, each tried twice
    pending, selected, tables = sweep.progress("hnko")
    assert selected is None and "lr" not in tables  # the round waits
    assert {j.label for j in pending} == {"muon_lr1e-5"}
    assert all(sweep.held(j) for j in pending)
    assert not sweep.current_jobs(("hnko",))
    assert any("HELD" in line for line in sweep.report_lines(("hnko",)))
