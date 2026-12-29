"""Test-set evaluation of saved models for the paper: per-trajectory errors.

For each saved model (``models/<name>.json``) and each setting, writes
``<out>/<problem>/<setting>/<name>__<interp>.npz`` with, per trajectory and per
stored time, the squared normalized errors (L2, H1, low/high Fourier) and the
squared drift and initial size of each conserved quantity, plus the prediction
and target of one fixed test trajectory (for figures). The paper's scripts turn
these into tables and plots; this script computes nothing aggregated.

Settings (``highdef_test`` is 512 points per axis at dt = 1/512, t in [0, 1];
every 8th point in space and every 8th (ZK: 16th) in time is the training grid):

    test        highdef_test on the training grid (the main test set)
    space       512 points per axis at the training time step
    time        training grid at dt = 1/512
    spacetime   512 points per axis at dt = 1/512
    long        long_test (training grid, t in [0, 50], stored every 50 steps)

Where a model interpolates (``INTERP_SETTINGS``: FNO stepper and HNKO between
time steps (KNO too), HNKO, ENO and the U-Net onto their training spatial grid), each method in
``--interp`` gives its own file: one method for space and time (linear), or
``<space>+<time>``, as fourier+cubic2 (Fourier in space, cubic spline in time; the
paper's refinement table). Time methods are those of ``interpax``. Elsewhere a model is evaluated once (interp ``none``). An existing file
is kept only if it was made from the same weights (SHA-256), else redone.

    CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu uv run python scripts/paper_eval.py \\
        models/igukno_kdv_tune_kdv_final_seed0_s0.json --settings test,long
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import inspect
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from examples.utils.evaluation import make_dataloader, make_eval_time  # noqa: E402
from examples.utils.model_io import load_model_export  # noqa: E402
from examples.utils.problem_specs import get_problem_spec  # noqa: E402
from examples.utils.conserved_quantities import conserved_quantity_error_terms  # noqa: E402
from gukno.utils.resample import resample_spatial  # noqa: E402
from gukno.utils.error_metrics import fourier_nmse, h1_nmse, nmse  # noqa: E402

# (spatial, temporal) skips that put highdef_test on the training grid.
TRAINING_GRID_SKIPS = {"kdv": (8, 8), "nls": (8, 8), "zk": (8, 16)}
SETTINGS = ("test", "space", "time", "spacetime", "long")
FIXED_INDEX = 0  # the test trajectory shown in figures, fixed before results
ZK_FIGURE_FRAMES = 5  # ZK: store this many evenly spaced frames of the sample
# ZK figure frames lie in t <= 0.5, its training horizon (2026-12-14).
FIGURE_HORIZON = {"zk": 0.5}
# Settings in which each model interpolates (``--interp``): FNO stepper and HNKO
# step in time (KNO too); HNKO, ENO and the U-Net resample their input to the training grid (HNKO and U-Net
# also its output; ENO queries any x and t). FNO layers take any grid, and
# GUKNO is continuous in time.
INTERP_SETTINGS = {
    "fno_stepper": {"time", "spacetime"},
    "kno": {"time", "spacetime"},
    "unet_stepper": {"space", "time", "spacetime"},
    "hnko": {"space", "time", "spacetime"},
    "eno": {"space", "spacetime"},
    "gukno": set(),
    "igukno": set(),  # GUKNO models saved before 2026-12-22
}


def loader_kwargs(problem: str, setting: str) -> dict:
    if setting == "long":
        return {"split": "long_test"}
    space, time_ = TRAINING_GRID_SKIPS[problem]
    spatial = {"test": space, "space": 1, "time": space, "spacetime": 1}[setting]
    temporal = {"test": time_, "space": time_, "time": 1, "spacetime": 1}[setting]
    return {"split": "highdef_test", "spatial_skips": spatial, "temporal_skips": temporal}


def invariant_key(label: str) -> str:
    """r'$\\mathcal{H}$' -> 'H' (the keys the training logs use)."""
    return label.split("{")[-1].split("}")[0]


ALIGN_FINE_POINTS = {1: 1024, 2: 256}  # shift grid per axis (1D, 2D): sub-grid steps


def aligned_nmse(u_pred, u_target, axes, phase: bool):
    """Relative squared L2 error after the best periodic shift of the prediction
    (and, if `phase`, the best global phase rotation e^{i theta}; NLS), per trajectory
    and time. Minimising |e^{i theta} a(x+s) - b|^2 over s and theta means maximising
    Re c(s) (|c(s)| with the phase), with c the cross-correlation
    c(s) = sum_x a(x+s) conj(b(x)) = (1/N) sum_k A_k conj(B_k) e^{2 pi i k s / N},
    evaluated on a shift grid ALIGN_FINE_POINTS / N times finer than the data grid
    (band-limited sub-grid shifts). Zero shift gives the plain relative L2."""
    a, b = u_pred[..., 0], u_target[..., 0]  # one channel (NLS: complex)
    axes = tuple(ax + 1 for ax in axes)  # the channel axis is gone
    prod = jnp.fft.fftn(a, axes=axes) * jnp.conj(jnp.fft.fftn(b, axes=axes))
    c = prod
    for ax in axes:
        n = c.shape[ax]
        r = max(1, ALIGN_FINE_POINTS[len(axes)] // n)
        k = jnp.fft.fftfreq(n) * n
        shifts = jnp.arange(n * r) / r
        phase_matrix = jnp.exp(2j * jnp.pi * shifts[:, None] * k[None, :] / n) / n
        c = jnp.moveaxis(jnp.tensordot(jnp.moveaxis(c, ax, -1), phase_matrix.T, axes=1),
                         -1, ax)
    score = jnp.abs(c) if phase else c.real
    best = jnp.max(score, axis=axes)
    norm_a = jnp.sum(jnp.abs(a) ** 2, axis=axes)
    norm_b = jnp.sum(jnp.abs(b) ** 2, axis=axes)
    return jnp.maximum(norm_a + norm_b - 2 * best, 0.0) / (norm_b + 1e-12)


# Derivatives in the invariants (H; NLS also P), as in the H1 norm. The solver conserves
# the finite-difference H of its own grid, but on the coarser evaluation grid the stencil
# itself adds drift: 2e-3 for KdV on the reference solutions, against 7e-5 (spectral).
INVARIANT_DERIVATIVE = "spectral"


def invariant_fn(fn):
    if "derivative_method" in inspect.signature(fn).parameters:
        return functools.partial(fn, derivative_method=INVARIANT_DERIVATIVE)
    return fn


def make_metric_fn(spec, aligned: bool = False):
    axes = spec.spatial_axes
    phase = spec.name == "nls"  # NLS: also the global phase symmetry u -> e^{i theta} u

    @jax.jit
    def per_trajectory(u_pred, u_target, u0):
        """Squared terms per trajectory and time: (batch, time) arrays."""
        dx = spec.dx(u0)
        out = {
            "l2": nmse(u_pred, u_target, axis=axes, dx=dx, periodic=spec.periodic),
            "h1": h1_nmse(u_pred, u_target, axis=axes, dx=dx, periodic=spec.periodic),
            "fourier_low": fourier_nmse(u_pred, u_target, axis=axes, dx=dx,
                                        modes_ratio=[0.0, 0.1]),
            "fourier_high": fourier_nmse(u_pred, u_target, axis=axes, dx=dx,
                                         modes_ratio=[0.1, 1.0]),
        }
        out = {k: v.mean(-1) for k, v in out.items()}  # over channels
        if aligned:
            out["l2_aligned"] = aligned_nmse(u_pred, u_target, axes, phase)
        for quantity in spec.conserved_quantities:
            num, den = conserved_quantity_error_terms(
                invariant_fn(quantity.fn), u_pred, u0, dx=dx, axes=quantity.axes or axes)
            key = invariant_key(quantity.label)
            out[f"{key}_num"] = num.mean(-1)
            out[f"{key}_den"] = jnp.broadcast_to(den, num.shape).mean(-1)
        return out

    return per_trajectory


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def existing_info(path: Path) -> dict:
    try:
        with np.load(path) as f:
            return json.loads(str(f["info"]))
    except (OSError, KeyError, ValueError):
        return {}


def can_skip(path: Path, digest: str, max_trajectories: int | None) -> bool:
    """An existing file is kept if it came from the same weights and covers at least
    the requested trajectories (a file without max_trajectories was a full run)."""
    info = existing_info(path)
    if info.get("weights_sha256") != digest:
        return False
    done = info.get("max_trajectories")
    if done is None:
        return True
    return max_trajectories is not None and done >= max_trajectories


# Models whose convolutions are sized in grid cells: on a finer grid they run on
# the training grid, like HNKO (input resampled to it, output back;
# 2026-12-14). FNO layers take any grid, so the FNO stepper runs on it directly.
TRAINING_GRID_MODELS = {"unet_stepper", "hnko"}


def split_interp(interp: str) -> tuple[str, str]:
    """(space, time) methods of an ``--interp`` value; a single method is both."""
    space, _, time_ = interp.partition("+")
    return space, time_ or space


def predict(model, model_type, spec, u0, t, interp, time_chunk=None):
    """Predictions at the times t; with time_chunk, a chunk of times at a time.
    Times are absolute (from u0), so chunks give the same predictions as one call;
    only the memory differs (ZK at 512 points and dt = 1/512 does not fit at once)."""
    space_interp, time_interp = split_interp(interp)
    if model_type == "eno":  # queried at any (t, x); only its input is resampled
        time_interp = "linear"  # the training grid is part of the fine one: exact
    pred_kwargs = {} if interp == "none" else {"interpolation_method": time_interp}
    grid, fine = tuple(spec.train_spatial_discretization), tuple(u0.shape[1:-1])
    resampled = model_type in TRAINING_GRID_MODELS and fine != grid
    periodic = spec.train_periodic_bcs
    if resampled:
        # Linear picks the training grid's points, which are part of the fine grid.
        u0 = resample_spatial(u0, grid, periodic=periodic, method="linear")

    def to_input_grid(pred):
        if not resampled:
            return pred
        b, n_t = pred.shape[:2]
        pred = resample_spatial(pred.reshape(b * n_t, *pred.shape[2:]), fine,
                                periodic=periodic, method=space_interp)
        return pred.reshape(b, n_t, *fine, pred.shape[-1])

    if not time_chunk or t.shape[0] <= time_chunk:
        return to_input_grid(model.inference(u0, t, **pred_kwargs))
    return jnp.concatenate(
        [to_input_grid(_chunk_inference(model, u0, t[i:i + time_chunk], pred_kwargs))
         for i in range(0, t.shape[0], time_chunk)], axis=1)


def _chunk_inference(model, u0, t, pred_kwargs):
    """One chunk of times. A continuous-time GUKNO goes through windowed_rollout,
    which decodes one time at a time. model.inference would take the first chunk
    (evenly spaced from t = 0) through the regular-grid rollout, which decodes every
    step of a whole Koopman block at once: on ZK space-time 64 steps at 512^2, 12 GB
    more than a 32 GB GPU has. The two agree (tests/test_inference_efficiency.py,
    test_irregular_times_agree_with_the_regular_grid)."""
    network = getattr(model, "latent_evolution_network", None)
    rollout = getattr(model, "rollout_type", None)
    dt_koop = getattr(model, "dt_koop", None)
    if (network is None or network.is_discrete or rollout not in ("physical", "latent")
            or not dt_koop):
        return model.inference(u0, t, **pred_kwargs)
    from gukno.networks.inference import windowed_rollout
    return windowed_rollout(model, u0, jnp.asarray(t, jnp.float32), dt_koop=float(dt_koop),
                            physical=rollout == "physical")


def evaluate(model, model_type, problem, setting, interp, batch_size, max_trajectories,
             time_chunk=None, all_frames=False):
    spec = get_problem_spec(problem)
    kwargs = loader_kwargs(problem, setting)
    t_end = spec.t_end_for_split(kwargs["split"])
    loader = make_dataloader(problem, batch_size=batch_size, steps="all", seed=0, **kwargs)
    inv = spec.make_inv_standardize_fn()
    metric_fn = make_metric_fn(spec, aligned=(setting == "long"))

    chunks, sample, seen, t = {}, None, 0, None
    iterator = iter(loader)
    try:
        for u0, u in iterator:
            if max_trajectories is not None and seen >= max_trajectories:
                break
            u0, u = jnp.asarray(u0), jnp.asarray(u)
            t = make_eval_time(u, t_end)
            pred = predict(model, model_type, spec, u0, t, interp, time_chunk)
            pred = jnp.reshape(pred, u.shape)
            u_pred, u_true, u0_phys = inv(pred), inv(u), inv(u0)
            for key, value in metric_fn(u_pred, u_true, u0_phys).items():
                chunks.setdefault(key, []).append(np.asarray(value))
            if seen <= FIXED_INDEX < seen + u.shape[0]:
                i = FIXED_INDEX - seen
                sample = {"sample_pred": np.asarray(u_pred[i]),
                          "sample_true": np.asarray(u_true[i]),
                          "sample_u0": np.asarray(u0_phys[i])}
            seen += u.shape[0]
    finally:
        if hasattr(iterator, "close"):
            iterator.close()

    result = {k: np.concatenate(v)[:max_trajectories] for k, v in chunks.items()}
    result["t"] = np.asarray(t)
    if sample is not None:
        if problem == "zk" and not all_frames:  # full ZK samples are up to 0.5 GB: keep a few
            last = int(np.sum(np.asarray(t) <= FIGURE_HORIZON.get(problem, np.inf) + 1e-9)) - 1
            frames = np.linspace(0, last, ZK_FIGURE_FRAMES).round().astype(int)
            result["sample_frames"] = frames
            for key in ("sample_pred", "sample_true"):
                sample[key] = sample[key][frames]
        result.update(sample)
    return result, kwargs


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("models", nargs="+", type=Path, help="models/<name>.json")
    parser.add_argument("--settings", default=",".join(SETTINGS))
    parser.add_argument("--interp", default="linear",
                        help="comma-separated interpolators for discrete-time models")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="default 10 (ZK at 512 points: 1)")
    parser.add_argument("--max-trajectories", type=int, default=None,
                        help="evaluate only the first N trajectories (smoke tests)")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "paper_eval")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--all-frames", action="store_true",
                        help="ZK: keep every frame of the sample trajectory (figures)")
    parser.add_argument("--time-chunk", type=int, default=None,
                        help="predict this many times per call (same result, less memory)")
    args = parser.parse_args()

    settings = [s for s in args.settings.split(",") if s]
    unknown = set(settings) - set(SETTINGS)
    if unknown:
        parser.error(f"unknown settings {sorted(unknown)}")

    for path in args.models:
        meta = json.loads(path.read_text())
        problem, name = meta["problem"], path.stem
        weights = path.with_suffix(".safetensors")
        digest = file_digest(weights)
        model = load_model_export(path)
        for setting in settings:
            interps = (args.interp.split(",") if setting in INTERP_SETTINGS[meta["model"]]
                       else ["none"])
            fine_space = setting in ("space", "spacetime")
            batch = args.batch_size or (1 if problem == "zk" and fine_space else 10)
            for interp in interps:
                out = args.out / problem / setting / f"{name}__{interp}.npz"
                if out.exists() and not args.overwrite and can_skip(out, digest,
                                                                    args.max_trajectories):
                    print(f"skip {out} (exists, same weights, enough trajectories)")
                    continue
                start = time.monotonic()
                result, kwargs = evaluate(model, meta["model"], problem, setting, interp, batch,
                                          args.max_trajectories, args.time_chunk,
                                          args.all_frames)
                info = {"model": meta["model"], "problem": problem, "run": name,
                        "setting": setting, "interp": interp, "loader": kwargs,
                        "fixed_index": FIXED_INDEX, "model_commit": meta.get("git_commit"),
                        "eval_commit": git_commit(),
                        "weights_sha256": digest,
                        "weights_mtime": weights.stat().st_mtime,
                        "rollout_type": getattr(model, "rollout_type", None),
                        "dt_koop": (float(model.dt_koop) if hasattr(model, "dt_koop")
                                    else None),
                        "num_trajectories": int(result["l2"].shape[0]),
                        "max_trajectories": args.max_trajectories,
                        "time_chunk": args.time_chunk,
                        "h1": "gradient (one derivative per axis)",
                        "invariant_derivative": INVARIANT_DERIVATIVE}
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_suffix(".tmp.npz")
                np.savez_compressed(tmp, info=json.dumps(info), **result)
                tmp.replace(out)
                l2 = np.sqrt(np.nanmean(result["l2"], axis=0))
                print(f"{name} {setting} {interp}: n={info['num_trajectories']} "
                      f"L2 first/last {l2[0]:.3g}/{l2[-1]:.3g} "
                      f"({time.monotonic() - start:.0f}s) -> {out}")


if __name__ == "__main__":
    main()
