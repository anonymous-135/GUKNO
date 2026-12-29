"""Baseline sweep under the GUKNO training strategy (FNO stepper, HNKO, ENO, KNO).

Every baseline gets GUKNO's budget and curriculum: 40k steps with rollout
horizons 8, 16, 32 and 64 (gradient windows 4, 4, 4, 8; warm restarts of the
cosine learning rate at the stage ends; early stopping late in the last stage),
and on ZK 20k steps up to horizon 16. ENO is a space-time query model with no
rollout horizon, so it trains in one stage for the same number of steps.

One configuration per model is selected and shared by every PDE. Candidates run
on KdV and NLS (seed 0); a candidate's score is the mean over the two PDEs of
its final validation L2 divided by the best L2 among that round's candidates.
The rounds build on the previous round's winner:

    lr      optimizer x learning rate (model defaults kept otherwise)
    size    the lr winner at about 4x the parameters
    extra   model-specific options (HNKO input noise, ENO physics weight)
    single  FNO and HNKO trained in one stage at horizon 8 (the old protocol)
    final   the selected configuration, seeds 0-2 on KdV, NLS and ZK

    uv run python scripts/baseline_sweep.py plan
    uv run python scripts/baseline_sweep.py run --protocol v2 --models fno_stepper --gpus 1
    uv run python scripts/baseline_sweep.py run --gpus 0,1,2 --push
    uv run python scripts/baseline_sweep.py run --gpus 1 --models eno --slow-gpus 1
    uv run python scripts/baseline_sweep.py report
    touch outputs/baseline_sweep/STOP      # stop after the current jobs

``run`` keeps going until every round is finished: when the queue is empty it
recomputes the job list from the results so far. Workers on one machine share
the queue through claim files; with ``--models`` two machines can split the
models between them. A crashed stage is retried at once (it resumes its
checkpoint). A run that stops on NaN is a result (scored as infinitely bad); any
other crash or a timeout is not: the job is retried in a later pass, and after
two such errors it is held, its round waits and ``report`` lists it.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gukno.training.default_curriculum import CurriculumStage, curriculum_stages  # noqa: E402

OUT = ROOT / "outputs" / "baseline_sweep"
LOGS = OUT / "logs"
MARKERS = OUT / "markers"
CLAIMS = OUT / "claims"
STATUS = OUT / "status.log"
HOUR = 3600
MODELS = ("fno_stepper", "hnko", "eno", "unet_stepper")
# Models run only when named (--models kno); protocol v2 only.
EXTRA_MODELS = ("kno",)
# One-step models rolled out step by step (same loss, rollout and gradient window).
STEPPERS = ("fno_stepper", "unet_stepper", "kno")
TUNE_PROBLEMS = ("kdv", "nls")
FINAL_PROBLEMS = ("kdv", "nls", "zk")
SEEDS = (0, 1, 2)
# (steps, maximum horizon) per PDE: the GUKNO budget.
BUDGET = {"kdv": (40_000, None), "nls": (40_000, None), "zk": (20_000, 16)}
ROUNDS = ("lr", "size", "extra", "single")
_lock = threading.Lock()

# Model defaults that differ from the per-model configs. FNO uses the
# factorized spectral convolution in every dimension, as GUKNO's couplings do
# (the same parameter count as the standard one in 1D). Its default width 175
# gives 2.70M parameters on KdV, 4.42M on NLS and 4.91M on ZK; GUKNO has 2.40M
# in 1D and 4.17M on ZK.
BASE = {
    "fno_stepper": ("--arch.spectral_conv_type", "factorized"),
    "hnko": (),
    # PDEArena's modern U-Net at width 64 (configs/unet_stepper.py).
    "unet_stepper": (),
    # ENO learns 8-step windows from random starts and restarts from its last
    # prediction every window, like the 8-step horizon of the other models.
    "eno": ("--arch.time_window_steps", "8"),
    # KNO (KoopmanLab, added 2026-12-15): the authors' demo size, o = 32, m = 16, r = 8.
    "kno": (),
}


def _lr(optimizer, lr):
    return ("--optim.optimizer", optimizer, "--optim.learning_rate", lr)


def _eno_lr(optimizer, factor):
    # ENO's two learning rates (operator 3e-4, energy 1e-4 by default) move together.
    return ("--optim.eno_optimizer", optimizer,
            "--optim.operator_learning_rate", f"{3e-4 * factor:.3g}",
            "--optim.energy_learning_rate", f"{1e-4 * factor:.3g}")


# Round "lr": label -> overrides. Each grid contains the model's default.
LR_GRID = {
    "fno_stepper": {f"{o}_lr{lr}": _lr(o, lr) for o in ("adamw", "muon")
                    for lr in ("1e-4", "3e-4", "1e-3", "3e-3")},
    "hnko": {f"{o}_lr{lr}": _lr(o, lr) for o in ("adamw", "muon")
             for lr in ("1e-5", "3e-5", "1e-4", "3e-4", "1e-3")},
    "eno": {f"{o}_lrx{f}": _eno_lr(o, f) for o in ("adamw", "muon")
            for f in (0.3, 1, 3, 10)},
    "unet_stepper": {f"{o}_lr{lr}": _lr(o, lr) for o in ("adamw", "muon")
                     for lr in ("1e-4", "3e-4", "1e-3", "3e-3")},
}
# Round "size": about 4x the parameters (twice the width).
SIZE = {
    "fno_stepper": ("--arch.hidden_dim", "350"),
    "hnko": ("--arch.hidden_dim", "500", "--arch.koopman_dim", "500"),
    "eno": ("--arch.hidden_dim", "600"),
    "kno": ("--arch.operator_size", "64"),  # the Koopman matrices hold almost all of it
    "unet_stepper": ("--arch.hidden_dim", "128"),
}
# Round "extra": label -> overrides added to the size winner.
EXTRA = {
    "fno_stepper": {},
    "unet_stepper": {},
    "hnko": {"noise0": ("--dataloader.noise", "0.0")},  # default 0.03
    "eno": {**{f"pen{w}": ("--loss_fn.weights.hamiltonian_pde_loss", w)
               for w in ("0.0", "1e-4", "1e-2")},  # default 1e-6
            # The paper's setting: one window over the whole training trajectory.
            "fullwindow": ("--arch.time_window_steps", "0")},
}


@dataclass(frozen=True)
class Job:
    model: str
    problem: str
    seed: int
    label: str
    overrides: tuple[str, ...]
    curriculum: bool = True
    round: str = ""
    short: bool = False  # the short budget, SHORT_BUDGET
    protocol: str = "v1"
    # HNKO (2026-12-14): select the best model on the decoded prediction error, as
    # FNO and GUKNO do; HNKO's own loss holds no such error. Gradients still pass
    # through the whole latent rollout: cutting them every 4 steps (commit 64938fa)
    # and capping the horizon at 16 (d25f705) did not stop the Koopman matrix from
    # breaking at learning rate 3e-3.
    select_on_prediction: bool = False
    # ENO (2026-12-14): train on successive windows, each restarting from the
    # model's own prediction, with GUKNO's horizons. Without it ENO only ever saw
    # windows that start from a true state, in one stage (the runs without "chain_").
    # The first chained runs ("chain_", 4-step windows) got worse at horizons 32 and
    # 64; 32-step windows ("chain32_", ENO_WINDOW) stayed stable (2026-12-15).
    chained: bool = False

    @property
    def name(self) -> str:
        # v1 short jobs (the k test) have their own labels; v2 runs the same
        # label short (tuning) and at full length (confirm, finals).
        tag = "" if self.protocol == "v1" else f"{self.protocol}{'short' if self.short else ''}_"
        if self.select_on_prediction:
            tag += "pred_"
        if self.chained:
            tag += f"chain{ENO_WINDOW}_"
        return f"bs_{self.model}_{self.problem}_{tag}{self.label}_s{self.seed}"


# Short budget (steps, maximum horizon): the first two stages, horizons 8 and 16.
SHORT_BUDGET = (20_000, 16)


def stages(job: Job) -> tuple[CurriculumStage, ...]:
    budget = V2_BUDGET if job.protocol == "v2" else BUDGET
    steps, cap = SHORT_BUDGET if job.short else budget[job.problem]
    if (job.model == "eno" and not job.chained) or not job.curriculum:
        return (CurriculumStage(0, 8, steps, 4),)
    stage_list = curriculum_stages(job.problem, steps, cap)
    if job.model == "eno":
        # A stage covers at least one window: 32 / 32 / 32 / 64 at the full
        # budget (two windows chained last), 32 / 32 on ZK and in short runs.
        stage_list = tuple(replace(s, horizon=max(s.horizon, ENO_WINDOW)) for s in stage_list)
    return stage_list


def _patience_start(stage_list) -> int:
    start = stage_list[-2].end_step if len(stage_list) > 1 else 0
    return start + int(0.8 * (stage_list[-1].end_step - start))


def stage_args(job: Job, stage: CurriculumStage) -> list[str]:
    stage_list = stages(job)
    final = stage.index == stage_list[-1].index
    args = [
        "--problem", job.problem,
        "--model", job.model,
        "--run_name", job.name,
        "--seed", str(job.seed),
        "--num_steps", str(stage.end_step),
        "--wandb.enabled", "false",
        "--optim.lr_schedule", "cosine_warm_restarts",
        "--optim.cosine_restart_steps", ",".join(str(s.end_step) for s in stage_list),
        "--optim.cosine_alpha", "0.001",
        "--dataloader.validation_seed", "0",
        "--dataloader.validation_drop_remainder", "false",
        # The metric name does not name the horizon: start each stage's
        # best-model search afresh.
        "--training.best_model_scope", f"stage{stage.index}-h{stage.horizon}",
        "--training.early_stopping_enabled", str(final).lower(),
        "--training.early_stopping_start_step", str(_patience_start(stage_list)),
        "--training.early_stopping_patience_steps", "10000",
        "--training.early_stopping_min_relative_delta", "0.001",
        "--training.validate_at_start", str(final and len(stage_list) > 1).lower(),
    ]
    if job.model in STEPPERS:
        args += ["--loss_fn.koopman_steps", str(stage.horizon),
                 "--loss_fn.repeat_steps", "1",
                 "--loss_fn.backprop_steps", str(stage.gradient_window)]
    elif job.model == "hnko":
        # HNKO's loss rolls the latent state out from the first state only.
        args += ["--loss_fn.koopman_steps", str(stage.horizon),
                 "--loss_fn.repeat_steps", "1"]
        if job.select_on_prediction:
            args += ["--training.best_model_metric", "val/prediction_loss"]
    elif job.model == "eno" and job.chained:
        args += ["--loss_fn.rollout_steps", str(stage.horizon),
                 "--loss_fn.backprop_windows", str(V2_GRADIENT_APPLICATIONS)]
    if job.model == "kno":
        # KNO's loss adds the reconstruction error: select on the prediction error.
        args += ["--training.best_model_metric", "val/prediction_loss"]
    if job.protocol == "v2":
        args += ["--optim.cosine_restart_warmup_steps", str(V2_RESTART_WARMUP)]
        if job.model in STEPPERS:  # k model applications of one step each
            args += ["--loss_fn.backprop_steps", str(V2_GRADIENT_APPLICATIONS)]
        if job.model in ("fno_stepper", "unet_stepper") and job.problem == "zk":
            # ZK's default 8 x 4 needs 45 GiB at horizon 16 for six FNO layers;
            # 4 x 8 gives the same update (32 samples) on a 32 GB GPU.
            args += ["--dataloader.apply_problem_batch_size_cap", "false",
                     "--dataloader.batch_size", "4",
                     "--optim.grad_accum_steps", "8"]
    base = V2_BASE if job.protocol == "v2" else BASE
    return [*args, *base[job.model], *job.overrides]


# --------------------------------------------------------------------------
# Results and selection

def final_l2(job: Job) -> float | None:
    """Final validation L2 of a finished job, inf if it diverged, None if pending."""
    if (MARKERS / f"{job.name}.failed").exists():
        return math.inf
    if not (MARKERS / f"{job.name}.done").exists():
        return None
    value = None
    path = LOGS / f"{job.name}.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if record.get("event") == "final_evaluation":
                value = float(record["metrics"]["l2"])  # the last stage's
    return math.inf if value is None or not math.isfinite(value) else value


def round_jobs(model: str, round_: str, base: tuple[str, str, tuple[str, ...]] | None):
    """Candidates of one round on the tuning PDEs; base = (label, overrides, curriculum)."""
    if round_ == "lr":
        candidates = [(label, ov, True) for label, ov in LR_GRID[model].items()]
    elif round_ == "size":
        candidates = [(f"{base[0]}_x4", (*base[1], *SIZE[model]), True)]
    elif round_ == "extra":
        candidates = [(f"{base[0]}_{label}", (*base[1], *ov), True)
                      for label, ov in EXTRA[model].items()]
    else:  # single
        candidates = [] if model == "eno" else [(f"{base[0]}_single", base[1], False)]
    return [Job(model, p, 0, label, ov, curriculum, round_)
            for label, ov, curriculum in candidates for p in TUNE_PROBLEMS]


def score(model: str, candidates: list[tuple[str, tuple, bool]]):
    """Mean over the tuning PDEs of L2 / best L2; None until all are finished."""
    table = {}
    for label, overrides, curriculum in candidates:
        values = []
        for problem in TUNE_PROBLEMS:
            value = final_l2(Job(model, problem, 0, label, overrides, curriculum))
            if value is None:
                return None
            values.append(value)
        table[label] = values
    best = [min(v[i] for v in table.values()) for i in range(len(TUNE_PROBLEMS))]
    return {label: sum(v / b if math.isfinite(v) and b > 0 else math.inf
                       for v, b in zip(values, best)) / len(best)
            for label, values in table.items()}


def progress(model: str):
    """(jobs to run now, selected config or None, per-round score tables)."""
    return progress_v2(model) if PROTOCOL == "v2" else progress_v1(model)


def progress_v1(model: str):
    tables = {}
    base = None
    for round_ in ROUNDS:
        jobs = round_jobs(model, round_, base)
        candidates = list(dict.fromkeys((j.label, j.overrides, j.curriculum) for j in jobs))
        # Each round competes with the winner so far.
        contest = ([base] if base else []) + candidates
        result = score(model, contest)
        if result is None:
            pending = [j for j in jobs if final_l2(j) is None]
            return pending, None, tables
        tables[round_] = result
        base = min(contest, key=lambda c: result[c[0]])
    label, overrides, curriculum = base
    finals = [Job(model, p, s, label, overrides, curriculum, "final")
              for s in SEEDS for p in FINAL_PROBLEMS]
    return [j for j in finals if final_l2(j) is None], base, tables


# --------------------------------------------------------------------------
# Protocol v2 (2026-12-07): the strategy settled on GUKNO and FNO.
#
# One strategy for every model: the horizon curriculum, a gradient window of
# k = 4 model applications in every stage (FNO 4 steps; GUKNO 4 blocks; HNKO
# rolls its latent state out from the first state and backpropagates through
# all of it), and a 1000-update ramp at every warm restart. Tuning rounds run
# on the short budget (20k steps, horizons 8 and 16) on KdV and NLS; the two
# best short candidates are then trained at the full budget ("confirm", seed
# 0), which selects the configuration; the confirm runs are seed 0 of the
# finals. The learning-rate grid is shared with GUKNO's ({1e-4, 3e-4, 1e-3,
# 3e-3, 1e-2}), with AdamW and Muon. Job names carry "v2_".
#
# 2026-12-08: 1e-2 joined the grid (GUKNO and FNO both chose 3e-3, the top of
# the old grid). ZK gets the 1D budget (40k steps; its curriculum ends at
# horizon 32, as GUKNO's) and no tuning of its own. ENO joins: its time window
# is GUKNO's Koopman block (4 steps), and its learning rates follow the grid
# (energy rate a third of the operator rate, as in its defaults).

PROTOCOL = "v1"
V2_RESTART_WARMUP = 1000
V2_GRADIENT_APPLICATIONS = 4
V2_LRS = ("1e-4", "3e-4", "1e-3", "3e-3", "1e-2")
# ZK: GUKNO's ZK curriculum (2026-12-08), 20k steps at horizons 8 and 16.
V2_BUDGET = {"kdv": (40_000, None), "nls": (40_000, None), "zk": (20_000, 16)}
# ENO's time window (2026-12-15): 32 steps. Chained 4-step windows (GUKNO's
# block) got worse at horizons 32 and 64 at every setting tried (NLS seed 0: 0.033
# after horizon 16, 0.161 after 64); 32 and 64 steps stayed stable (NLS 0.023 / 0.026,
# KdV 0.026 / 0.023), and 32 still trains on its own rollout (two windows at 64).
ENO_WINDOW = 32
V2_BASE = {**BASE, "eno": ("--arch.time_window_steps", str(ENO_WINDOW))}


def _eno_v2_lr(optimizer, lr):
    return ("--optim.eno_optimizer", optimizer, "--optim.operator_learning_rate", lr,
            "--optim.energy_learning_rate", f"{float(lr) / 3:.3g}")


V2_LR_GRID = {
    "fno_stepper": {f"{o}_lr{lr}": _lr(o, lr) for o in ("adamw", "muon") for lr in V2_LRS},
    "unet_stepper": {f"{o}_lr{lr}": _lr(o, lr) for o in ("adamw", "muon") for lr in V2_LRS},
    "hnko": {f"{o}_lr{lr}": _lr(o, lr) for o in ("adamw", "muon") for lr in V2_LRS},
    "eno": {f"{o}_lr{lr}": _eno_v2_lr(o, lr) for o in ("adamw", "muon") for lr in V2_LRS},
    # KNO: Muon acts on its hidden 1x1 layer (w0); every other weight uses Muon's
    # Adam fallback.
    "kno": {f"{o}_lr{lr}": _lr(o, lr) for o in ("adamw", "muon") for lr in V2_LRS},
}
# Round "arch": one change at a time to the size winner, two options at most
# per model (GUKNO itself uses 16 Fourier modes and was tuned on a similar
# small set of architecture options).
V2_ARCH = {
    "fno_stepper": {"modes32": ("--arch.modes", "32"), "layers6": ("--arch.num_layers", "6")},
    # The increment u_{n+1} - u_n instead of u_{n+1}; three blocks per level.
    "unet_stepper": {"residual": ("--arch.residual", "true"),
                     "blocks3": ("--arch.blocks_per_level", "3")},
    "hnko": {"layers6": ("--arch.num_layers", "6"), "koopman500": ("--arch.koopman_dim", "500")},
    "eno": {},
    # KNO: 32 Fourier modes (as FNO's option), and the authors' nonlinear variant
    # (tanh after every application of I + K).
    "kno": {"modes32": ("--arch.modes", "32"), "nonlinear": ("--arch.linear_type", "false")},
}
# Round "extra" under v2: ENO's window is fixed to GUKNO's block (no full window).
# ENO's physics weight lambda (2026-12-10): the paper's grid {1e-8, ..., 1e-1},
# selected by validation like the authors; 1e-6 is the config value, so the size
# winner already covers it. lambda = 0 is excluded: the energy network then gets
# no gradient and the model is a plain MLP operator, not ENO (an earlier v2
# selection picked 0 by 0.1% over 1e-6; those runs are superseded).
ENO_PENALTIES = ("1e-8", "1e-7", "1e-5", "1e-4", "1e-3", "1e-2", "1e-1")
V2_EXTRA = {**EXTRA, "kno": {}, "eno": {f"pen{w}": ("--loss_fn.weights.hamiltonian_pde_loss", w)
                             for w in ENO_PENALTIES}}
V2_SHORT_ROUNDS = ("lr", "size", "arch", "extra")
V2_CONFIRM = 2
# HNKO (2026-12-14): both of its best short candidates use learning rate 3e-3 and
# broke at horizon 32 or 64, which the short budget never reaches. Its confirm
# round therefore holds these candidates: lower AdamW rates, and the size round
# again at rates that are stable. Muon at 3e-4 and 1e-3, next in the short
# ranking, is left out because both broke at full length under v1. A candidate
# that breaks (``broke``) in any run is rejected, in favour of the next best.
V2_HNKO_CONFIRM = {
    **{f"adamw_lr{lr}": _lr("adamw", lr) for lr in ("1e-3", "3e-4", "1e-4")},
    **{f"adamw_lr{lr}_x4": (*_lr("adamw", lr), *SIZE["hnko"]) for lr in ("1e-3", "3e-4")},
}
# ENO (2026-12-15): both best short candidates (Muon 1e-2, larger size, lambda
# 1e-2 and 1e-3) rose 9 to 16% in the last stage, where two windows are first
# chained, and were rejected. As for HNKO, the confirm round then holds the same
# settings at the next lower rate, which stayed stable in the window tests.
V2_ENO_CONFIRM_LOWER = {
    f"muon_lr3e-3_x4_pen{w}": (*_eno_v2_lr("muon", "3e-3"), *SIZE["eno"],
                               "--loss_fn.weights.hamiltonian_pde_loss", w)
    for w in ("1e-2", "1e-3")
}
BROKEN_FACTOR = 1.1
# Models whose confirm candidates are rejected if any run broke (HNKO broke past
# horizon 16, which the short rounds never reach; ENO too since 2026-12-15).
# KNO: CONFIRM_FALLBACK.
BROKEN_REJECTED = ("hnko", "eno")


def v2_job(model, problem, seed, label, overrides, round_="", short=False) -> Job:
    # HNKO's full-length runs select their best model on the prediction error.
    return Job(model, problem, seed, label, overrides, True, round_, short, "v2",
               select_on_prediction=model == "hnko" and not short,
               chained=model == "eno")


def broke(job: Job) -> bool:
    """Diverged, or ended clearly worse than at the end of an earlier stage."""
    if (final := final_l2(job)) is None:
        return False
    if not math.isfinite(final):
        return True
    records = [json.loads(line) for line in (LOGS / f"{job.name}.jsonl").read_text().splitlines()]
    values = [r["metrics"]["l2"] for r in records if r.get("event") == "final_evaluation"]
    return final > BROKEN_FACTOR * min(values)


def _v2_jobs(model, candidates, round_, short, seeds=(0,), problems=TUNE_PROBLEMS):
    return [v2_job(model, p, s, label, ov, round_, short)
            for s in seeds for label, ov in candidates for p in problems]


def _v2_score(model, candidates, short):
    """Mean over the tuning PDEs of L2 / best L2; None until all are finished."""
    table = {}
    for label, overrides in candidates:
        values = [final_l2(v2_job(model, p, 0, label, overrides, short=short))
                  for p in TUNE_PROBLEMS]
        if any(v is None for v in values):
            return None
        table[label] = values
    best = [min(v[i] for v in table.values()) for i in range(len(TUNE_PROBLEMS))]
    return {label: sum(v / b if math.isfinite(v) and b > 0 else math.inf
                       for v, b in zip(values, best)) / len(best)
            for label, values in table.items()}


def progress_v2(model: str):
    if model not in V2_LR_GRID:
        raise ValueError(f"protocol v2 does not cover {model} yet")
    tables, base, short_seen = {}, None, {}
    for round_ in V2_SHORT_ROUNDS:
        if round_ == "lr":
            candidates = list(V2_LR_GRID[model].items())
        elif round_ == "size":
            candidates = [(f"{base[0]}_x4", (*base[1], *SIZE[model]))]
        elif round_ == "arch":
            candidates = [(f"{base[0]}_{label}", (*base[1], *ov))
                          for label, ov in V2_ARCH[model].items()]
        else:
            candidates = [(f"{base[0]}_{label}", (*base[1], *ov))
                          for label, ov in V2_EXTRA[model].items()]
        short_seen.update(candidates)
        contest = ([base] if base else []) + candidates
        result = _v2_score(model, contest, short=True)
        if result is None:
            jobs = _v2_jobs(model, candidates, round_, short=True)
            return [j for j in jobs if final_l2(j) is None], None, tables
        tables[round_] = result
        base = min(contest, key=lambda c: result[c[0]])
    # Confirm the best short candidates over all rounds at the full budget.
    overall = _v2_score(model, list(short_seen.items()), short=True)
    tables["short"] = overall
    if model in CONFIRM_FALLBACK:
        return _confirm_with_fallback(model, short_seen, overall, tables)
    top = (list(V2_HNKO_CONFIRM.items()) if model == "hnko" else
           sorted(short_seen.items(), key=lambda c: overall[c[0]])[:V2_CONFIRM])
    result = _v2_score(model, top, short=False)
    if result is None:
        jobs = _v2_jobs(model, top, "confirm", short=False)
        return [j for j in jobs if final_l2(j) is None], None, tables
    tables["confirm"] = result
    if model in BROKEN_REJECTED:
        stable = [c for c in top if not any(
            broke(j) for j in _v2_jobs(model, [c], "final", short=False, seeds=SEEDS))]
        if not stable and model == "eno" and not set(top) & set(V2_ENO_CONFIRM_LOWER):
            lower = list(V2_ENO_CONFIRM_LOWER.items())
            if _v2_score(model, lower, short=False) is None:
                jobs = _v2_jobs(model, lower, "confirm", short=False)
                return [j for j in jobs if final_l2(j) is None], None, tables
            top = lower
            tables["confirm-lower"] = _v2_score(model, top, short=False)
            stable = [c for c in top if not any(
                broke(j) for j in _v2_jobs(model, [c], "final", short=False, seeds=SEEDS))]
        if not stable:
            return [], None, tables
        top = stable
        result = _v2_score(model, top, short=False)
    selected = min(top, key=lambda c: result[c[0]])
    finals = _v2_jobs(model, [selected], "final", short=False, seeds=SEEDS,
                      problems=FINAL_PROBLEMS)
    # ENO fails on ZK; all three seeds are reported all the same (2026-12-18;
    # on 2026-12-11 only seed 0 was run).
    return [j for j in finals if final_l2(j) is None], (*selected, True), tables


# KNO (2026-12-15): if every confirm candidate breaks, the next V2_CONFIRM short
# candidates are confirmed, until one is stable. Untrained runs (L2 >= 0.9) never
# count as stable; if every candidate broke, the best full-length score among the
# trained ones is selected (2026-12-16: every KNO candidate got worse at H32/H64).
CONFIRM_FALLBACK = ("kno",)


UNTRAINED_L2 = 0.9


def untrained(job: Job) -> bool:
    """No better than predicting zero (relative L2 near 1): never counts as stable."""
    value = final_l2(job)
    return value is not None and value >= UNTRAINED_L2


def _confirm_with_fallback(model, short_seen, overall, tables):
    ranked = sorted(short_seen.items(), key=lambda c: overall[c[0]])
    n = V2_CONFIRM
    while True:
        top = ranked[:n]
        result = _v2_score(model, top, short=False)
        if result is None:
            jobs = _v2_jobs(model, top, "confirm", short=False)
            return [j for j in jobs if final_l2(j) is None], None, tables
        tables["confirm"] = result
        stable = [c for c in top if not any(
            broke(j) or untrained(j) for j in _v2_jobs(model, [c], "final", short=False, seeds=SEEDS))]
        if stable:
            break
        if n >= len(ranked):
            # Every candidate got worse at long horizons (KNO, 2026-12-16): select
            # the best full-length score among those that learned anything, as for FNO.
            stable = [c for c in top if not any(
                untrained(j) for j in _v2_jobs(model, [c], "final", short=False, seeds=SEEDS))]
            if not stable:
                return [], None, tables
            break
        n += V2_CONFIRM
    result = _v2_score(model, stable, short=False)
    selected = min(stable, key=lambda c: result[c[0]])
    finals = _v2_jobs(model, [selected], "final", short=False, seeds=SEEDS,
                      problems=FINAL_PROBLEMS)
    return [j for j in finals if final_l2(j) is None], (*selected, True), tables


MAX_ERRORS = 2


def errors(job: Job) -> int:
    path = MARKERS / f"{job.name}.errors"
    return int(path.read_text()) if path.exists() else 0


def held(job: Job) -> bool:
    """Crashed or timed out MAX_ERRORS times (not a divergence): its round waits."""
    return errors(job) >= MAX_ERRORS


# Splitting a model's finals across machines (2026-12-12): claims and markers are
# per machine, and the selection needs the tuning logs, so another machine runs
# the finals of a named configuration (--final LABEL), and each machine is limited
# to its share (--problems, --seeds).
FINAL_LABEL: str | None = None
ONLY_PROBLEMS: tuple[str, ...] | None = None
ONLY_SEEDS: tuple[int, ...] | None = None


def label_overrides(model: str, label: str) -> tuple[str, ...]:
    """Overrides of a v2 label: the lr-grid entry, then x4 (SIZE) and arch/extra options."""
    parts = label.split("_")
    lr_label = "_".join(parts[:2])
    if lr_label not in V2_LR_GRID[model]:
        raise ValueError(f"unknown learning-rate label {lr_label!r} for {model}")
    overrides = list(V2_LR_GRID[model][lr_label])
    options = {**V2_ARCH[model], **V2_EXTRA[model]}
    for part in parts[2:]:
        if part == "x4":
            overrides += SIZE[model]
        elif part in options:
            overrides += options[part]
        else:
            raise ValueError(f"unknown option {part!r} in {label!r}")
    return tuple(overrides)


def current_jobs(models) -> list[Job]:
    jobs = []
    for model in models:
        if FINAL_LABEL:
            label = (FINAL_LABEL, label_overrides(model, FINAL_LABEL))
            jobs += [j for j in _v2_jobs(model, [label], "final", short=False, seeds=SEEDS,
                                         problems=FINAL_PROBLEMS)
                     if final_l2(j) is None and not held(j)]
        else:
            jobs += [j for j in progress(model)[0] if not held(j)]
    jobs = [j for j in jobs if (ONLY_PROBLEMS is None or j.problem in ONLY_PROBLEMS)
            and (ONLY_SEEDS is None or j.seed in ONLY_SEEDS)]
    # Spread the models across the workers.
    return sorted(jobs, key=lambda j: (j.round == "final", j.seed, j.problem == "zk"))


# --------------------------------------------------------------------------
# Queue

def say(*msg):
    line = " ".join(str(m) for m in (time.strftime("%F %T"), *msg))
    print(line, flush=True)
    with _lock, STATUS.open("a") as f:
        f.write(line + "\n")


def claim(name: str) -> bool:
    path = CLAIMS / name
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{socket.gethostname()} {os.getpid()}".encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                _, pid = path.read_text().split()
                os.kill(int(pid), 0)
                return False
            except ProcessLookupError:
                path.unlink(missing_ok=True)
            except (ValueError, OSError):
                return False
    return False


def run_stage(job: Job, stage: CurriculumStage, gpu: int, timeout: float):
    log = LOGS / f"{job.name}.log"
    cmd = [sys.executable, str(ROOT / "examples" / "train.py"), *stage_args(job, stage)]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1",
           "GUKNO_RUN_SUMMARY_PATH": str(LOGS / f"{job.name}.jsonl")}
    with log.open("a") as out:
        print("$ " + " ".join(cmd), file=out, flush=True)
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                                start_new_session=True, env=env)
        try:
            return proc.wait(timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(60)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            return "timeout"


def _diverged(job: Job, offset: int) -> bool:
    log = LOGS / f"{job.name}.log"
    text = log.read_text(errors="ignore")[offset:] if log.exists() else ""
    # The training loop reports a non-finite run as "NaN detected" or
    # "Infinity detected" (validation grace, 2026-12-08).
    return "NaN detected" in text or "Infinity detected" in text


def run_job(job: Job, gpu: int, timeout: float) -> str:
    """'done', 'diverged' (NaN: a valid result, scored inf) or 'error'."""
    deadline = time.monotonic() + timeout
    log = LOGS / f"{job.name}.log"
    for stage in stages(job):
        marker = MARKERS / f"{job.name}.stage{stage.index}.done"
        if marker.exists():
            continue
        for attempt in (1, 2):
            say(f"[gpu{gpu}] start", job.name, f"stage {stage.index} H={stage.horizon}",
                "attempt", attempt)
            offset = log.stat().st_size if log.exists() else 0
            code = run_stage(job, stage, gpu, max(60.0, deadline - time.monotonic()))
            say(f"[gpu{gpu}] exit", code, job.name, f"stage {stage.index}")
            if code == 0 or code == "timeout":
                break
            if _diverged(job, offset):
                return "diverged"
            time.sleep(30)  # retried once; the stage resumes its checkpoint
        if code != 0:
            return "error"
        marker.touch()
    return "done"


def worker(models, gpu: int, timeout: float):
    while not (OUT / "STOP").exists():
        job = next((j for j in current_jobs(models) if claim(j.name)), None)
        if job is None:
            if not current_jobs(models):
                break  # every round is finished, or waits on held jobs
            time.sleep(300)  # wait for jobs claimed by other workers
            continue
        cost = 1.5 if job.problem == "zk" else 1.0
        result = run_job(job, gpu, timeout * cost)
        if result == "done":
            (MARKERS / f"{job.name}.done").touch()
        elif result == "diverged":
            (MARKERS / f"{job.name}.failed").touch()
            say(f"[gpu{gpu}] DIVERGED", job.name)
        else:  # a crash or timeout is not a result: retry later, then hold
            (MARKERS / f"{job.name}.errors").write_text(str(errors(job) + 1))
            say(f"[gpu{gpu}] ERROR", job.name, f"({errors(job)} of {MAX_ERRORS})")
        (CLAIMS / job.name).unlink(missing_ok=True)
    say(f"[gpu{gpu}] worker exiting")


# --------------------------------------------------------------------------
# Reports and pushing

def _report_job(model, problem, seed, label, short) -> Job:
    if PROTOCOL == "v2":
        return v2_job(model, problem, seed, label, (), short=short)
    return Job(model, problem, seed, label, (), True, "", short, PROTOCOL)


def report_lines(models) -> list[str]:
    lines = []
    for model in models:
        pending, selected, tables = progress(model)
        lines.append(f"## {model}")
        for round_, table in tables.items():
            for label, value in sorted(table.items(), key=lambda kv: kv[1]):
                short = PROTOCOL == "v2" and round_ != "confirm"
                l2 = [final_l2(_report_job(model, p, 0, label, short)) for p in TUNE_PROBLEMS]
                lines.append(f"{round_:7} {value:8.3f}  {label}  "
                             + "  ".join(f"{p}={v:.4g}" for p, v in zip(TUNE_PROBLEMS, l2)
                                         if v is not None))
        lines.append(f"selected: {selected[0] if selected else '(pending)'}; "
                     f"next: {', '.join(j.name for j in pending[:6]) or '-'}")
        stuck = [j.name for j in pending if held(j)]
        if stuck:
            lines.append(f"HELD after {MAX_ERRORS} crashes or timeouts (delete "
                         f"markers/<job>.errors to retry): {', '.join(stuck)}")
        if selected:
            for problem in FINAL_PROBLEMS:
                values = [final_l2(_report_job(model, problem, s, selected[0], False))
                          for s in SEEDS]
                lines.append(f"final {problem}: " + " ".join(
                    "-" if v is None else f"{v:.4g}" for v in values))
        lines.append("")
    return lines


PUSH_FOLDER: str | None = None  # default <host>-baselines


def push_results(models):
    from results_branch import BRANCH, WORKTREE, ensure_worktree, git  # noqa: PLC0415

    for _ in range(3):
        try:
            ensure_worktree()
            dest = WORKTREE / (PUSH_FOLDER or f"{socket.gethostname()}-baselines")
            if dest.exists():
                shutil.rmtree(dest)
            (dest / "logs").mkdir(parents=True)
            if STATUS.exists():
                shutil.copy2(STATUS, dest / "status.log")
            for path in LOGS.glob("*.jsonl"):
                shutil.copy2(path, dest / "logs" / path.name)
            for path in LOGS.glob("*.log"):
                text = path.read_text(errors="ignore").replace("\r", "\n")
                lines = [line for line in text.splitlines() if line.strip()]
                (dest / "logs" / f"{path.stem}.tail.log").write_text("\n".join(lines[-200:]) + "\n")
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                    capture_output=True, text=True).stdout.strip()
            (dest / "README.txt").write_text(
                f"updated {time.strftime('%F %T %Z')}\ncommit {commit}\n\n"
                + ("\n".join(f"final {FINAL_LABEL}: {j.name}" for j in current_jobs(models))
                   if FINAL_LABEL else "\n".join(report_lines(models))))
            git("add", "-A", cwd=WORKTREE)
            if git("diff", "--cached", "--quiet", cwd=WORKTREE, check=False).returncode:
                git("commit", "-qm", f"Baseline sweep {time.strftime('%F %T')}", cwd=WORKTREE)
                git("push", "-q", "origin", f"HEAD:{BRANCH}", cwd=WORKTREE)
                say("pushed results")
            return
        except (subprocess.CalledProcessError, OSError) as exc:
            say("push failed:", str(getattr(exc, "stderr", "") or exc)[-300:])
            time.sleep(60)


# Gradient-window test (2026-12-07): k model applications of FNO (one time
# step each), held for all stages, on the short budget at FNO's default
# configuration.
KTEST_K = (1, 4)


def ktest_jobs() -> list[Job]:
    return [Job("fno_stepper", p, 0, f"ktest_k{k}", ("--loss_fn.backprop_steps", str(k)),
                round="ktest", short=True)
            for k in KTEST_K for p in TUNE_PROBLEMS]


def run_ktest(gpu: int, timeout: float) -> int:
    for job in ktest_jobs():
        if final_l2(job) is not None or not claim(job.name):
            continue
        for _ in range(MAX_ERRORS):
            result = run_job(job, gpu, timeout)
            if result != "error":
                break
        marker = {"done": "done", "diverged": "failed"}.get(result)
        if marker:
            (MARKERS / f"{job.name}.{marker}").touch()
        say(f"[gpu{gpu}] ktest", job.name, result, final_l2(job))
        (CLAIMS / job.name).unlink(missing_ok=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("plan", "run", "report", "ktest"))
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--gpus", default="0", help="comma-separated; one worker per GPU")
    ap.add_argument("--slow-gpus", default="", help="GPUs that get 3x the timeout")
    ap.add_argument("--hours", type=float, default=8.0, help="timeout per KdV/NLS job")
    ap.add_argument("--push", action="store_true", help="push a snapshot every hour")
    ap.add_argument("--protocol", choices=("v1", "v2"), default="v1",
                    help="v2: short tuning rounds, top-2 confirmation, k = 4, restart ramp")
    ap.add_argument("--final", default=None, metavar="LABEL",
                    help="v2: run the finals of this configuration (e.g. muon_lr1e-3_x4_residual) "
                         "without the selection rounds (another machine selected it)")
    ap.add_argument("--problems", default=None, help="only jobs on these PDEs, e.g. zk")
    ap.add_argument("--seeds", default=None, help="only jobs with these seeds, e.g. 1,2")
    ap.add_argument("--push-folder", default=None,
                    help="results-branch folder for --push (default <host>-baselines; "
                         "that folder is replaced on every push)")
    a = ap.parse_args(argv)
    global PROTOCOL, FINAL_LABEL, ONLY_PROBLEMS, ONLY_SEEDS, PUSH_FOLDER
    PROTOCOL = a.protocol
    FINAL_LABEL, PUSH_FOLDER = a.final, a.push_folder
    if FINAL_LABEL and PROTOCOL != "v2":
        ap.error("--final needs --protocol v2")
    ONLY_PROBLEMS = tuple(a.problems.split(",")) if a.problems else None
    ONLY_SEEDS = tuple(int(x) for x in a.seeds.split(",")) if a.seeds else None
    models = tuple(m for m in a.models.split(",") if m)
    if unknown := set(models) - set(MODELS) - set(EXTRA_MODELS):
        ap.error(f"unknown models {sorted(unknown)}")
    for path in (LOGS, MARKERS, CLAIMS):
        path.mkdir(parents=True, exist_ok=True)
    if a.command == "report":
        print("\n".join(report_lines(models)))
        return 0
    if a.command == "plan":
        for job in current_jobs(models):
            print(f"{job.round:6} {job.name}: {' '.join(job.overrides) or '(defaults)'}"
                  f"{'' if job.curriculum else ' [single stage]'}")
        return 0
    gpus = [int(g) for g in a.gpus.split(",")]
    slow = {int(g) for g in a.slow_gpus.split(",") if g}
    if a.command == "ktest":
        return run_ktest(gpus[0], a.hours * HOUR * (3 if gpus[0] in slow else 1))
    stop = threading.Event()
    if a.push:
        push_results(models)

        def pusher():
            while not stop.wait(HOUR):
                push_results(models)

        threading.Thread(target=pusher, daemon=True).start()
    say(f"baseline sweep ({','.join(models)}) on {socket.gethostname()} gpus {gpus}")
    threads = []
    for i, gpu in enumerate(gpus):
        timeout = a.hours * HOUR * (3 if gpu in slow else 1)
        threads.append(threading.Thread(target=worker, args=(models, gpu, timeout)))
        threads[-1].start()
        if i + 1 < len(gpus):
            time.sleep(120)  # stagger startup (data loading, compilation)
    for t in threads:
        t.join()
    stop.set()
    say("baseline sweep finished")
    if a.push:
        push_results(models)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
