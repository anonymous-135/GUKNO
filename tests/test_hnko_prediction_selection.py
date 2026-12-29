"""HNKO: the best model can be selected on the decoded prediction error."""

import importlib.util
import json
from pathlib import Path
import sys

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from baselines.hnko import HNKO
from baselines.loss_fns_hnko import get_loss_fn
from configs.hnko import get_config
from examples.utils.problem_specs import get_problem_spec
from examples.utils.training import parse_train_args, prepare_config

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("baseline_sweep_bp", ROOT / "scripts" / "baseline_sweep.py")
sweep = importlib.util.module_from_spec(_spec)
sys.modules["baseline_sweep_bp"] = sweep
_spec.loader.exec_module(sweep)


def _model():
    return HNKO(koopman_dim=8, q=4, spatial_discretization=(16,), rngs=nnx.Rngs(0),
                encoder_args={"hidden_dim": 8, "num_layers": 2},
                decoder_args={"hidden_dim": 8, "num_layers": 2})


def test_prediction_loss_is_the_decoded_rollout_error_and_only_a_metric():
    model = _model()
    config = get_config()
    config.dataloader.num_steps = config.loss_fn.koopman_steps = 8
    loss_fn = get_loss_fn(config)
    u = jax.random.normal(jax.random.key(3), (2, 9, 16, 1))
    batch = (u[:, 0], u[:, 1:])
    total, (terms, metrics) = loss_fn(model, batch, None)
    assert "prediction_loss" not in terms and "prediction_loss" not in loss_fn.training_metrics
    np.testing.assert_allclose(total, sum(terms.values()), rtol=1e-6)
    prediction = model(batch[0], koopman_steps=8)
    np.testing.assert_allclose(metrics["prediction_loss"], jnp.mean((prediction - batch[1]) ** 2), rtol=1e-4)


@pytest.mark.parametrize("problem", ("kdv", "zk"))
def test_only_the_selection_metric_and_the_name_change(problem):
    plain = sweep.Job("hnko", problem, 0, "t", (), protocol="v2")
    job = sweep.Job("hnko", problem, 0, "t", (), protocol="v2", select_on_prediction=True)
    assert plain.name == f"bs_hnko_{problem}_v2_t_s0"
    assert job.name == f"bs_hnko_{problem}_v2_pred_t_s0"
    assert sweep.stages(job) == sweep.stages(plain)
    for stage in sweep.stages(job):
        configs = []
        for j in (job, plain):
            args, config = parse_train_args(sweep.stage_args(j, stage))
            prepare_config(config, args, get_problem_spec(problem))
            configs.append(config)
        assert configs[0].training.best_model_metric == "val/prediction_loss"
        assert configs[1].training.best_model_metric == "val/total_loss"
        configs[0].training.best_model_metric = "val/total_loss"
        assert configs[0] == configs[1]


def _finish(job, *l2):
    """One final_evaluation line per stage."""
    (sweep.MARKERS / f"{job.name}.done").touch()
    (sweep.LOGS / f"{job.name}.jsonl").write_text("".join(
        json.dumps({"event": "final_evaluation", "metrics": {"l2": v}}) + "\n" for v in l2))


@pytest.fixture
def confirmed(tmp_path, monkeypatch):
    """HNKO with finished short rounds and confirm runs; 1e-3 x4 broke on KdV."""
    for name in ("LOGS", "MARKERS", "CLAIMS"):
        path = tmp_path / name.lower()
        path.mkdir()
        monkeypatch.setattr(sweep, name, path)
    monkeypatch.setattr(sweep, "PROTOCOL", "v2")
    while (jobs := sweep.progress("hnko")[0])[0].round != "confirm":
        for job in jobs:
            _finish(job, 0.1)
    final = {"adamw_lr1e-3": 0.50, "adamw_lr3e-4": 0.52, "adamw_lr1e-4": 0.53,
             "adamw_lr1e-3_x4": 0.40, "adamw_lr3e-4_x4": 0.51}
    for job in jobs:
        best_stage = 0.3 if (job.label, job.problem) == ("adamw_lr1e-3_x4", "kdv") else 0.6
        _finish(job, best_stage, final[job.label])


def test_a_broken_candidate_is_not_selected(confirmed):
    pending, selected, tables = sweep.progress("hnko")
    assert min(tables["confirm"], key=tables["confirm"].get) == "adamw_lr1e-3_x4"
    assert selected[0] == "adamw_lr1e-3"
    assert {j.label for j in pending} == {"adamw_lr1e-3"}
    assert any("selected: adamw_lr1e-3;" in line for line in sweep.report_lines(("hnko",)))


def test_a_seed_that_breaks_passes_the_selection_on(confirmed):
    pending, _, _ = sweep.progress("hnko")
    broken = next(j for j in pending if (j.problem, j.seed) == ("nls", 2))
    _finish(broken, 0.5, 0.56)
    assert sweep.broke(broken)
    assert sweep.progress("hnko")[1][0] == "adamw_lr3e-4_x4"
    _finish(broken, 0.5, 0.54)  # within 10%: not broken
    assert sweep.progress("hnko")[1][0] == "adamw_lr1e-3"


def test_zk_does_not_affect_the_selection(confirmed):
    pending, _, _ = sweep.progress("hnko")
    _finish(next(j for j in pending if (j.problem, j.seed) == ("zk", 0)), 0.5, 9.0)
    assert sweep.progress("hnko")[1][0] == "adamw_lr1e-3"
