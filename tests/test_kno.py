"""KNO baseline (KoopmanLab port): the model, its loss and its sweep wiring."""

import importlib.util
import json
from pathlib import Path
import sys

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from baselines.kno import KNO
from examples.utils.model_factories import get_model_factory
from examples.utils.problem_specs import get_problem_spec
from examples.utils.training import get_loss_fn_for_model, parse_train_args, prepare_config

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("baseline_sweep_kno", ROOT / "scripts" / "baseline_sweep.py")
sweep = importlib.util.module_from_spec(_spec)
sys.modules["baseline_sweep_kno"] = sweep
_spec.loader.exec_module(sweep)


def _reference_step(model, u):
    """The KoopmanLab forward pass written out in NumPy (complex weights, rfft)."""
    p = lambda x: np.asarray(x[...])  # noqa: E731
    lin = lambda layer, x: x @ p(layer.kernel) + p(layer.bias)  # noqa: E731
    K = p(model.koopman_layer.real) + 1j * p(model.koopman_layer.imag)
    m = model.koopman_layer.modes
    z0 = np.tanh(lin(model.enc, u))
    z = z0
    for _ in range(model.decompose):
        if model.spatial_dims == 1:
            f = np.fft.rfft(z, axis=1)
            out = np.zeros_like(f)
            out[:, :m] = np.einsum("bmi,iom->bmo", f[:, :m], K)
            z = z + np.fft.irfft(out, n=z.shape[1], axis=1)
        else:
            f = np.fft.rfft2(z, axes=(1, 2))
            out = np.zeros_like(f)
            out[:, :m, :m] = np.einsum("bxyi,ioxy->bxyo", f[:, :m, :m], K)
            out[:, -m:, :m] = np.einsum("bxyi,ioxy->bxyo", f[:, -m:, :m], K)
            z = z + np.fft.irfft2(out, s=z.shape[1:3], axes=(1, 2))
    return lin(model.dec, np.tanh(lin(model.hidden_layers, z0) + z))


@pytest.mark.parametrize("spatial_dims", (1, 2))
def test_step_matches_the_reference_forward_pass(spatial_dims):
    model = KNO(spatial_dims=spatial_dims, operator_size=8, modes=4, decompose=3, rngs=nnx.Rngs(0))
    # Enlarge K so that it matters (its initial scale is 1/o^2).
    model.koopman_layer.real[...] *= 20.0
    model.koopman_layer.imag[...] *= 20.0
    shape = (2, 16, 1) if spatial_dims == 1 else (2, 16, 12, 1)
    u = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    np.testing.assert_allclose(np.asarray(model.step(jnp.asarray(u))), _reference_step(model, u),
                               atol=2e-5, rtol=1e-4)


def test_rollout_repeats_the_step_and_reconstructs_each_input():
    model = KNO(complex_valued=True, operator_size=8, modes=4, decompose=2, rngs=nnx.Rngs(1))
    rng = np.random.default_rng(1)
    u0 = jnp.asarray(rng.standard_normal((2, 16, 1)) + 1j * rng.standard_normal((2, 16, 1)),
                     dtype=jnp.complex64)
    pred, recon = model.rollout(u0, 5, 2)
    assert pred.shape == recon.shape == (2, 5, 16, 1) and pred.dtype == jnp.complex64
    u = u0
    for i in range(5):
        np.testing.assert_allclose(recon[:, i], model.reconstruct(u), atol=1e-5)
        u = model.step(u)
        np.testing.assert_allclose(pred[:, i], u, atol=1e-5)
    np.testing.assert_allclose(model(u0, steps=5, backprop_steps=2), pred, atol=1e-6)


def test_gradients_are_cut_between_windows():
    model = KNO(operator_size=4, modes=2, decompose=1, rngs=nnx.Rngs(0))
    u0 = jnp.asarray(np.random.default_rng(2).standard_normal((1, 8, 1)), dtype=jnp.float32)
    u2 = model.rollout(u0, 2, -1)[0][:, -1]

    def grad(fn):
        return nnx.grad(fn)(model).enc.kernel[...]

    cut = grad(lambda m: m.rollout(u0, 4, 2)[0][:, -1].sum())
    full = grad(lambda m: m.rollout(u0, 4, -1)[0][:, -1].sum())
    restarted = grad(lambda m: m.rollout(jax.lax.stop_gradient(u2), 2, -1)[0][:, -1].sum())
    np.testing.assert_allclose(cut, restarted, rtol=1e-5, atol=1e-7)
    assert not np.allclose(cut, full)


@pytest.mark.parametrize("problem, params", (("kdv", 33921), ("nls", 33986), ("zk", 525441)))
def test_factory_builds_the_authors_default_size(problem, params):
    args, config = parse_train_args(["--problem", problem, "--model", "kno"])
    spec = get_problem_spec(problem)
    prepare_config(config, args, spec)
    model = get_model_factory("kno")(spec, config.arch, rngs=nnx.Rngs(0))
    assert sum(x.size for x in jax.tree.leaves(nnx.state(model, nnx.Param))) == params
    assert model.dt == spec.train_dt


def test_loss_weights_prediction_and_summed_reconstruction():
    args, config = parse_train_args(["--problem", "kdv", "--model", "kno",
                                     "--loss_fn.koopman_steps", "3", "--loss_fn.backprop_steps", "2"])
    prepare_config(config, args, get_problem_spec("kdv"))
    assert config.dataloader.num_steps == 3
    model = KNO(operator_size=8, modes=4, decompose=2, rngs=nnx.Rngs(0))
    rng = np.random.default_rng(3)
    u0 = jnp.asarray(rng.standard_normal((2, 64, 1)), dtype=jnp.float32)
    traj = jnp.asarray(rng.standard_normal((2, 3, 64, 1)), dtype=jnp.float32)
    total, (terms, metrics) = get_loss_fn_for_model("kno")(config)(model, (u0, traj), None)
    assert metrics["prediction_loss"] == terms["u_loss"]
    np.testing.assert_allclose(total, 5 * terms["u_loss"] + 0.5 * terms["reconstruction_loss"], rtol=1e-6)


@pytest.fixture
def v2(tmp_path, monkeypatch):
    for name in ("LOGS", "MARKERS", "CLAIMS"):
        path = tmp_path / name.lower()
        path.mkdir()
        monkeypatch.setattr(sweep, name, path)
    monkeypatch.setattr(sweep, "PROTOCOL", "v2")


def test_sweep_trains_kno_like_the_fno_stepper(v2):
    assert "kno" not in sweep.MODELS  # run only when named
    pending, _, _ = sweep.progress("kno")
    assert len(pending) == 20 and {j.round for j in pending} == {"lr"}
    for job in (pending[0], sweep.v2_job("kno", "zk", 0, "x", (), "final")):
        for stage in sweep.stages(job):
            args, config = parse_train_args(sweep.stage_args(job, stage))
            prepare_config(config, args, get_problem_spec(job.problem))
            assert config.loss_fn.koopman_steps == config.dataloader.num_steps == stage.horizon
            assert config.loss_fn.backprop_steps == 4
            assert config.training.best_model_metric == "val/prediction_loss"
            assert config.optim.cosine_restart_warmup_steps == 1000
    for label, overrides in {"x4": sweep.SIZE["kno"], **sweep.V2_ARCH["kno"]}.items():
        job = sweep.v2_job("kno", "zk", 0, label, overrides, short=True)
        args, config = parse_train_args(sweep.stage_args(job, sweep.stages(job)[0]))
        prepare_config(config, args, get_problem_spec("zk"))
        model = get_model_factory("kno")(get_problem_spec("zk"), config.arch, rngs=nnx.Rngs(0))
        assert model.step(jnp.zeros((1, 64, 64, 1))).shape == (1, 64, 64, 1)
    job = sweep.v2_job("kno", "kdv", 0, "n", sweep.V2_ARCH["kno"]["nonlinear"], short=True)
    args, config = parse_train_args(sweep.stage_args(job, sweep.stages(job)[0]))
    prepare_config(config, args, get_problem_spec("kdv"))
    assert config.arch.linear_type is False


def _finish(job, values):
    """values: l2 at the end of each stage; the last is the final one."""
    (sweep.MARKERS / f"{job.name}.done").touch()
    (sweep.LOGS / f"{job.name}.jsonl").write_text("".join(
        json.dumps({"event": "final_evaluation", "metrics": {"l2": v}}) + "\n" for v in values))


def test_broken_confirm_candidates_fall_through_to_the_next_ones(v2):
    for _ in range(4):  # lr, size, arch, extra
        pending, selected, tables = sweep.progress("kno")
        assert selected is None
        if pending[0].round == "confirm":
            break
        for job in pending:  # rank the short candidates by learning rate
            lr = float(job.label.split("_lr")[1].split("_")[0])
            _finish(job, [0.01 / lr * 1e-3 + 0.001 * ("muon" in job.label)])
    first = {j.label for j in pending}
    assert len(first) == 2 and not any(j.short for j in pending)
    for job in pending:  # both break: their last stage ends 50% above the best
        _finish(job, [0.02, 0.03])
    pending, selected, tables = sweep.progress("kno")
    assert selected is None and {j.round for j in pending} == {"confirm"}
    second = {j.label for j in pending}
    assert len(second) == 2 and not second & first
    for job in pending:
        _finish(job, [0.03, 0.02])
    pending, selected, _ = sweep.progress("kno")
    assert selected[0] in second and {j.round for j in pending} == {"final"}


def test_untrained_runs_are_never_stable_and_degraded_ones_still_select(v2, monkeypatch):
    monkeypatch.setattr(sweep, "V2_LR_GRID", {"kno": {"a": (), "b": (), "c": ()}})
    monkeypatch.setattr(sweep, "SIZE", {**sweep.SIZE, "kno": ("--arch.operator_size", "64")})
    monkeypatch.setattr(sweep, "V2_ARCH", {**sweep.V2_ARCH, "kno": {}})
    short = {"a": 0.01, "b": 0.02, "c": 0.03, "a_x4": 0.04}
    for _ in range(4):
        pending, selected, _ = sweep.progress("kno")
        if pending[0].round == "confirm":
            break
        for job in pending:
            _finish(job, [short[job.label]])
    full = {"a": [0.02, 0.05], "b": [0.99, 0.99], "c": [0.01, 0.03], "a_x4": [0.02, 0.06]}
    while selected is None:
        assert {j.round for j in pending} == {"confirm"}
        for job in pending:
            _finish(job, full[job.label])
        pending, selected, _ = sweep.progress("kno")
    # all trained candidates broke; b never trained; c has the best final score
    assert selected[0] == "c" and {j.round for j in pending} == {"final"}
