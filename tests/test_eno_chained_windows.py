"""ENO trained on successive windows that restart from its own prediction."""

import importlib.util
from pathlib import Path
import sys

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from baselines.loss_fns_eno import get_loss_fn
from examples.utils.data import load_trajectories, point_loader
from examples.utils.model_factories import get_model_factory
from examples.utils.problem_specs import get_problem_spec
from examples.utils.training import make_dataloaders_fn, parse_train_args, prepare_config

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("baseline_sweep_chain", ROOT / "scripts" / "baseline_sweep.py")
sweep = importlib.util.module_from_spec(_spec)
sys.modules["baseline_sweep_chain"] = sweep
_spec.loader.exec_module(sweep)

WINDOW = 4


def _setup(problem="kdv", rollout=16, *extra):
    args, config = parse_train_args([
        "--problem", problem, "--model", "eno", "--arch.time_window_steps", str(WINDOW),
        "--arch.hidden_dim", "16", "--loss_fn.weights.hamiltonian_pde_loss", "1e-3",
        "--loss_fn.rollout_steps", str(rollout), *extra])
    spec = get_problem_spec(problem)
    prepare_config(config, args, spec)
    return spec, config, get_model_factory("eno")(spec, config.arch, rngs=nnx.Rngs(0))


def _batch(problem, rollout, batch_size=4, num_points=6):
    loader = point_loader(problem, split="validation", batch_size=batch_size, seed=3,
                          num_points=num_points, window_steps=WINDOW, rollout_steps=rollout)
    return tuple(jnp.asarray(a) for a in next(iter(loader)))


def test_the_loader_chains_windows_after_one_true_state():
    trajectories, _ = load_trajectories("kdv", "validation")
    spec = get_problem_spec("kdv")
    u0, values, t, x = (np.asarray(a) for a in _batch("kdv", 16, 16, 50))
    assert values.shape[:3] == (16, 4, 50) and t.shape == (16, 4, 50)
    local = np.rint(t / spec.train_dt).astype(int)
    np.testing.assert_allclose(t, local * spec.train_dt, atol=1e-6)
    assert local[:, 0].min() == 0 and local[:, 1:].min() == 1 and local.max() == WINDOW
    for b in range(16):
        traj, start = next(
            (u, int(i)) for u in map(np.asarray, (trajectories[k] for k in range(len(trajectories))))
            for i in np.flatnonzero(np.all(u == u0[b][None], axis=(1, 2))))
        space = np.rint(x[b, ..., 0] / (spec.domain[0] / traj.shape[1])).astype(int)
        steps = start + WINDOW * np.arange(4)[:, None] + local[b]
        np.testing.assert_array_equal(values[b], traj[steps, space])


@pytest.mark.parametrize("rollout", (6, 10_000))
def test_the_rollout_must_be_whole_windows_inside_the_trajectory(rollout):
    with pytest.raises(ValueError, match="rollout_steps"):
        _batch("kdv", rollout)


@pytest.mark.parametrize("problem", ("kdv", "nls"))
def test_the_chained_loss_restarts_as_inference_does(problem):
    """The data term equals the error of ``inference`` at the same points."""
    spec, config, model = _setup(problem)
    u0, values, t, x = _batch(problem, 16)
    _, (terms, metrics) = get_loss_fn(config)(model, (u0, values, t, x), None)

    start, errors, physics = u0, [], []
    for w in range(4):
        pred, u_t, rhs = model.terms(start, t[:, w], x[:, w])
        errors.append(jnp.mean(jnp.sum((pred - values[:, w]) ** 2, -1)) / values.shape[-1])
        physics.append(jnp.mean((u_t - rhs) ** 2))
        start = model(start, t=jnp.asarray([model.t_max]))[:, 0]
    np.testing.assert_allclose(terms["u_loss"], jnp.mean(jnp.stack(errors)), rtol=1e-4)
    np.testing.assert_allclose(terms["hamiltonian_pde_loss"], jnp.mean(jnp.stack(physics)), rtol=1e-4)
    np.testing.assert_allclose(metrics["total_loss"],
                               terms["u_loss"] + 1e-3 * terms["hamiltonian_pde_loss"], rtol=1e-5)
    if problem == "kdv":  # the chain's last state is inference at the rollout's end
        np.testing.assert_allclose(
            model.inference(u0, jnp.asarray([4 * model.t_max]))[:, 0], start, rtol=1e-3, atol=1e-5)


def test_one_window_gives_the_single_window_loss():
    _, chained, model = _setup(rollout=WINDOW)
    _, single, _ = _setup(rollout=0)
    u0, values, t, x = _batch("kdv", WINDOW)
    a, _ = get_loss_fn(chained)(model, (u0, values, t, x), None)
    b, _ = get_loss_fn(single)(model, (u0, values[:, 0], t[:, 0], x[:, 0]), None)
    np.testing.assert_allclose(a, b, rtol=1e-6)


def test_the_gradient_is_cut_every_backprop_windows():
    """Only windows 0 and 1 depend on u0 through the gradient when k = 2."""
    _, _, model = _setup()
    batch = _batch("kdv", 16)

    def grad_u0(k, perturb):
        _, config, _ = _setup("kdv", 16, "--loss_fn.backprop_windows", str(k))
        loss = get_loss_fn(config)
        u0, values, t, x = batch
        values = values.at[:, 2:].add(perturb)  # targets of the last two windows
        return jax.grad(lambda u: loss(model, (u, values, t, x), None)[0])(u0)

    np.testing.assert_array_equal(grad_u0(2, 0.0), grad_u0(2, 1.0))
    assert not np.allclose(grad_u0(-1, 0.0), grad_u0(-1, 1.0))
    assert np.any(np.asarray(grad_u0(2, 0.0)) != 0)


def test_the_training_dataloaders_follow_the_config():
    spec, config, _ = _setup(rollout=16)
    config.dataloader.batch_size = 2
    config.dataloader.validation_batch_size = 2
    for loader in make_dataloaders_fn(spec, "eno")(config):
        assert next(iter(loader))[2].shape[:2] == (2, 4)


def test_the_sweep_trains_eno_on_32_step_windows():
    job = sweep.v2_job("eno", "nls", 0, "x", ())
    assert job.name == "bs_eno_nls_v2_chain32_x_s0"
    assert [s.horizon for s in sweep.stages(job)] == [32, 32, 32, 64]
    for stage in sweep.stages(job):
        args, config = parse_train_args(sweep.stage_args(job, stage))
        prepare_config(config, args, get_problem_spec("nls"))
        assert (config.loss_fn.rollout_steps, config.loss_fn.backprop_windows) == (stage.horizon, 4)
        assert config.arch.time_window_steps == 32
    short = sweep.v2_job("eno", "kdv", 0, "x", (), short=True)
    assert [s.horizon for s in sweep.stages(short)] == [32, 32]
    assert [s.horizon for s in sweep.stages(sweep.v2_job("eno", "zk", 0, "x", ()))] == [32, 32]
    # Other models keep the shared curriculum.
    assert [s.horizon for s in sweep.stages(sweep.v2_job("fno_stepper", "kdv", 0, "x", ()))] == [8, 16, 32, 64]


def test_broken_eno_confirm_candidates_fall_back_to_the_lower_rate(tmp_path, monkeypatch):
    for name in ("LOGS", "MARKERS", "CLAIMS"):
        (tmp_path / name).mkdir()
        monkeypatch.setattr(sweep, name, tmp_path / name)
    monkeypatch.setattr(sweep, "PROTOCOL", "v2")
    results = {}
    monkeypatch.setattr(sweep, "final_l2", lambda job: results.get(job.name))
    monkeypatch.setattr(sweep, "broke", lambda job: "lr1e-2" in job.label and not job.short)
    for _ in range(12):  # finish the short rounds and the confirm round, best at 1e-2
        pending, selected, _ = sweep.progress("eno")
        if not pending or any(j.label in sweep.V2_ENO_CONFIRM_LOWER for j in pending):
            break
        for j in pending:
            value = 0.02
            if "muon_lr1e-2" in j.name:
                value = {"_x4_pen1e-2": 0.009, "_x4_pen1e-3": 0.0095}.get(j.label[len("muon_lr1e-2"):], 0.01)
            results[j.name] = value * (1 if j.problem == "kdv" else 2)
    lower = {j.label for j in pending}
    assert lower == set(sweep.V2_ENO_CONFIRM_LOWER) and all(not j.short for j in pending)
    for j in pending:
        results[j.name] = 0.03 if "pen1e-3" in j.label else 0.04
    pending, selected, tables = sweep.progress("eno")
    assert selected[0] == "muon_lr3e-3_x4_pen1e-3" and "confirm-lower" in tables
    assert all(j.label == "muon_lr3e-3_x4_pen1e-3" for j in pending)
    assert sorted((j.problem, j.seed) for j in pending) == [
        ("kdv", 1), ("kdv", 2), ("nls", 1), ("nls", 2), ("zk", 0), ("zk", 1), ("zk", 2)]
