from pathlib import Path

import pytest

from examples.utils.problem_specs import get_problem_spec
from examples.utils.training import parse_train_args, prepare_config
from gukno.training.default_curriculum import CurriculumRequest, curriculum_stages, stage_args
from gukno.training.early_stopping import EarlyStoppingTracker


@pytest.mark.parametrize(("num_steps", "start"), ((40_000, 38_000), (100_000, 86_000)))
def test_final_stage_patience_starts_late_in_the_cosine(num_steps, start):
    request = CurriculumRequest(problem="nls", seeds=(0,), gpus=("0",), num_steps=num_steps, project_root=Path.cwd())
    final = curriculum_stages("nls", num_steps)[-1]
    args, config = parse_train_args(stage_args(request, "test", final, 0))
    prepare_config(config, args, get_problem_spec("nls"))
    assert config.training.early_stopping_enabled is True
    assert config.training.early_stopping_start_step == start


def test_best_model_is_tracked_before_patience_starts():
    tracker = EarlyStoppingTracker(start_step=86_000, patience_steps=10_000, min_relative_delta=0.001)
    assert tracker.observe(1.0, 30_000) == (True, False)
    assert tracker.observe(0.8, 50_000) == (True, False)
    assert tracker.observe(0.9, 60_000) == (False, False)  # no stop before start_step
    assert tracker.best_step == 50_000
    assert tracker.reference_value is None
    assert tracker.observe(0.85, 86_000) == (False, False)  # patience starts here
    assert tracker.observe(0.85, 96_000) == (False, True)
    assert tracker.best_value == pytest.approx(0.8)
