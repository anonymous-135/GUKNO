"""Warm-restart schedule options: a ramp at every restart and decaying peaks."""

import numpy as np
import pytest
from functools import partial

from examples.utils.problem_specs import get_problem_spec
from examples.utils.training import parse_train_args, prepare_config
from gukno.utils.optimizers import get_lr_schedule

LR, ALPHA = 1e-3, 1e-3
approx = partial(pytest.approx, rel=1e-4)  # float32 schedules
ENDS = "1000,2000,4000"


def _schedule(**kwargs):
    f = get_lr_schedule("cosine_warm_restarts", warmup_steps=100, learning_rate=LR,
                        alpha=ALPHA, restart_steps=ENDS, **kwargs)
    return lambda step: float(f(step))


def test_the_defaults_jump_back_to_the_full_peak():
    f = _schedule()
    assert f(100) == approx(LR)
    assert f(999) == approx(ALPHA * LR, rel=1e-2)
    assert f(1000) == approx(LR)
    assert f(2000) == approx(LR)


def test_restart_warmup_ramps_from_the_previous_end_to_the_peak():
    f = _schedule(restart_warmup_steps=200)
    assert f(1000) == approx(ALPHA * LR)
    assert f(1100) == pytest.approx(0.5 * (ALPHA * LR + LR))
    assert f(1200) == approx(LR)
    assert f(1999) == pytest.approx(ALPHA * LR, rel=1e-2)  # the cycle still decays fully
    assert f(2200) == approx(LR)
    values = [f(s) for s in range(1000, 1201)]
    assert np.all(np.diff(values) > 0)


def test_cycle_decay_scales_each_peak():
    f = _schedule(restart_warmup_steps=200, cycle_decay=0.5)
    assert f(100) == approx(LR)
    assert f(1200) == approx(0.5 * LR)
    assert f(2000) == approx(ALPHA * 0.5 * LR)
    assert f(2200) == approx(0.25 * LR)
    assert f(3999) == approx(ALPHA * 0.25 * LR, rel=1e-2)


def test_invalid_options_are_rejected():
    with pytest.raises(ValueError, match="cycle_decay"):
        _schedule(cycle_decay=0.0)
    with pytest.raises(ValueError, match="shorter than every"):
        _schedule(restart_warmup_steps=1000)


@pytest.mark.parametrize("model", ("gukno", "fno_stepper", "hnko", "eno"))
def test_every_model_config_accepts_the_options(model):
    args, config = parse_train_args([
        "--problem", "kdv", "--model", model,
        "--optim.lr_schedule", "cosine_warm_restarts",
        "--optim.cosine_restart_steps", "10000,20000",
        "--optim.cosine_restart_warmup_steps", "500",
        "--optim.cosine_cycle_decay", "0.5",
    ])
    prepare_config(config, args, get_problem_spec("kdv"))
    assert config.optim.cosine_restart_warmup_steps == 500
    assert config.optim.cosine_cycle_decay == 0.5


def test_continuous_cycles_step_down_smoothly_to_each_next_peak():
    f = _schedule(cycle_decay=0.5, continuous=True)
    assert f(100) == approx(LR)
    assert f(1000) == approx(0.5 * LR)
    assert f(2000) == approx(0.25 * LR)
    assert f(3999) == approx(ALPHA * 0.25 * LR, rel=1e-2)
    values = [f(s) for s in range(100, 4000)]
    assert np.all(np.diff(values) <= 1e-12)  # monotone: no restart
    with pytest.raises(ValueError, match="no restart"):
        _schedule(cycle_decay=0.5, continuous=True, restart_warmup_steps=100)


def test_runs_saved_before_the_options_existed_still_resume(tmp_path):
    import json
    from gukno.utils import run_config

    args, config = parse_train_args(["--problem", "kdv", "--model", "hnko"])
    prepare_config(config, args, get_problem_spec("kdv"))
    snapshot = run_config.config_snapshot(config)
    for key in ("cosine_restart_warmup_steps", "cosine_cycle_decay", "cosine_continuous"):
        del snapshot["optim"][key]
    (tmp_path / run_config.RUN_CONFIG_NAME).write_text(json.dumps({"config": snapshot}))
    run_config.check_resume_config(tmp_path, config)  # the old behavior: resumes
    config.optim.cosine_cycle_decay = 0.5
    with pytest.raises(ValueError, match="cosine_cycle_decay"):
        run_config.check_resume_config(tmp_path, config)
