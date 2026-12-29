"""ENO's time window: random starts in the point loader and the model's t_max."""

import numpy as np
import pytest

from examples.utils.data import load_trajectories, point_loader
from examples.utils.model_factories import get_model_factory
from examples.utils.problem_specs import get_problem_spec
from examples.utils.training import parse_train_args, prepare_config

WINDOW = 8


def _batch(window_steps, **kwargs):
    loader = point_loader("kdv", split="validation", batch_size=16, seed=3,
                          window_steps=window_steps, **kwargs)
    return [np.asarray(a) for a in next(iter(loader))]


def _locate(u0, trajectories):
    """(trajectory, time index) of the stored state equal to u0."""
    for i in range(len(trajectories)):
        traj = np.asarray(trajectories[i])
        hits = np.flatnonzero(np.all(traj == u0[None], axis=tuple(range(1, traj.ndim))))
        if hits.size:
            return traj, int(hits[0])
    raise AssertionError("u0 is not a stored state")


def test_windowed_points_start_at_a_random_state_and_stay_in_the_window():
    trajectories, _ = load_trajectories("kdv", "validation")
    num_times = np.asarray(trajectories[0]).shape[0]
    dt = get_problem_spec("kdv").train_dt
    u0, values, t, x = _batch(WINDOW)
    starts = []
    for b in range(u0.shape[0]):
        traj, start = _locate(u0[b], trajectories)
        starts.append(start)
        assert start + WINDOW <= num_times - 1
        steps = np.rint(t[b] / dt).astype(int)
        np.testing.assert_allclose(t[b], steps * dt, atol=1e-6)  # times from the start
        assert steps.min() >= 0 and steps.max() <= WINDOW
        space = np.rint(x[b, :, 0] / (get_problem_spec("kdv").domain[0] / traj.shape[1])).astype(int)
        np.testing.assert_array_equal(values[b], traj[start + steps, space])
    assert len(set(starts)) > 1 and max(starts) > 0


def test_without_a_window_points_cover_the_trajectory_from_its_first_state():
    trajectories, _ = load_trajectories("kdv", "validation")
    u0, _, t, _ = _batch(0)
    assert all(_locate(u0[b], trajectories)[1] == 0 for b in range(u0.shape[0]))
    assert t.max() > WINDOW * get_problem_spec("kdv").train_dt


def test_the_window_must_fit_in_the_stored_trajectory():
    with pytest.raises(ValueError, match="window_steps"):
        point_loader("kdv", split="validation", window_steps=10_000)


@pytest.mark.parametrize("problem", ("kdv", "nls"))
def test_the_config_option_sets_the_window_of_model_and_loaders(problem, monkeypatch):
    spec = get_problem_spec(problem)
    args, config = parse_train_args(["--problem", problem, "--model", "eno",
                                     "--arch.time_window_steps", str(WINDOW)])
    prepare_config(config, args, spec)
    from flax import nnx

    model = get_model_factory("eno")(spec, config.arch, rngs=nnx.Rngs(0))
    assert model.t_max == pytest.approx(WINDOW * spec.train_dt)
    assert float(model.t[-1]) == pytest.approx(WINDOW * spec.train_dt)

    seen = []
    module = spec.eno_dataloaders_module
    monkeypatch.setattr(module, "get_dataloaders", lambda **kw: seen.append(kw))
    from examples.utils.training import make_dataloaders_fn

    make_dataloaders_fn(spec, "eno")(config)
    assert [kw["window_steps"] for kw in seen] == [WINDOW, WINDOW]


def test_the_default_keeps_the_papers_single_window():
    spec = get_problem_spec("kdv")
    args, config = parse_train_args(["--problem", "kdv", "--model", "eno"])
    prepare_config(config, args, spec)
    from flax import nnx

    model = get_model_factory("eno")(spec, config.arch, rngs=nnx.Rngs(0))
    assert config.arch.time_window_steps == 0
    assert model.t_max == pytest.approx(spec.t_end_train)
