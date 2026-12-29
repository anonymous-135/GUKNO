"""Queue the baseline reruns, one job per GPU.

Prints the commands by default. Nothing is launched without ``--execute``.

    python scripts/run_baselines.py tune --gpus 0,1,2,3
    python scripts/run_baselines.py final --gpus 0,1,2,3 \
        --fno-optimizer muon --fno-lr 1e-3 --fno-backprop -1
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import itertools
import os
from pathlib import Path
from queue import Empty, Queue
import shlex
import subprocess
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROBLEMS = ("kdv", "nls", "zk")
BASELINES = ("fno_stepper", "hnko", "eno")
SEEDS = (0, 1, 2)
TUNE_STEPS = 7500
FINAL_STEPS = 50000

# FNO widths chosen to match the GUKNO parameter count (about 1.21M in 1D and
# 2.09M in 2D). Extrapolated from counts at other widths; check with
# --count_params before the final runs.
FNO_WIDTH = {"kdv": 117, "nls": 92, "zk": 114}

FNO_TUNE_GRID = {
    "optimizer": ("adamw", "muon"),
    "lr": ("1e-4", "3e-4", "1e-3"),
    "backprop": (-1, 1),
}


@dataclass(frozen=True)
class Job:
    name: str
    problem: str
    model: str
    seed: int
    steps: int
    overrides: tuple[str, ...] = ()

    def command(self, *, suite: str, wandb: bool) -> list[str]:
        command = [
            sys.executable,
            "examples/train.py",
            "--problem", self.problem,
            "--model", self.model,
            "--run_name", self.name,
            "--seed", str(self.seed),
            "--num_steps", str(self.steps),
            # Only the final model pickle is kept, to save disk space.
            "--checkpointing.enabled", "false",
            "--checkpointing.load", "false",
            *self.overrides,
        ]
        if wandb:
            command += ["--wandb.group", f"{suite}_{self.model}_{self.problem}"]
        else:
            command += ["--wandb.enabled", "false"]
        return command


def fno_overrides(problem: str, optimizer: str, lr: str, backprop: int) -> tuple[str, ...]:
    """FNO settings: same horizon as GUKNO and matched width."""
    overrides = (
        "--loss_fn.koopman_steps", "8",
        "--loss_fn.repeat_steps", "1",
        "--loss_fn.backprop_steps", str(backprop),
        "--arch.hidden_dim", str(FNO_WIDTH[problem]),
        "--optim.optimizer", optimizer,
        "--optim.learning_rate", lr,
    )
    if problem == "zk":
        overrides += ("--arch.spectral_conv_type", "factorized")
    return overrides


def tune_jobs(suite: str) -> list[Job]:
    """FNO grid on KdV. HNKO and ENO keep their previously selected configs."""
    return [
        Job(
            name=f"{suite}_{optimizer}_lr{lr}_bp{backprop}_kdv_seed0",
            problem="kdv",
            model="fno_stepper",
            seed=0,
            steps=TUNE_STEPS,
            overrides=fno_overrides("kdv", optimizer, lr, backprop),
        )
        for optimizer, lr, backprop in itertools.product(*FNO_TUNE_GRID.values())
    ]


def final_jobs(
    suite: str,
    *,
    models: tuple[str, ...],
    problems: tuple[str, ...],
    seeds: tuple[int, ...],
    fno_choice: tuple[str, str, int] | None,
) -> list[Job]:
    if "fno_stepper" in models and fno_choice is None:
        raise ValueError(
            "Final FNO runs need --fno-optimizer, --fno-lr and --fno-backprop "
            "from the tuning stage."
        )
    return [
        Job(
            name=f"{suite}_{problem}_seed{seed}",
            problem=problem,
            model=model,
            seed=seed,
            steps=FINAL_STEPS,
            overrides=(
                fno_overrides(problem, *fno_choice)
                if model == "fno_stepper"
                else ()
            ),
        )
        # 1D problems and the first seed come first, so partial results are useful.
        for seed, problem, model in itertools.product(seeds, problems, models)
    ]


def run_queue(jobs, *, gpus, suite, wandb, memory_fraction) -> int:
    log_dir = PROJECT_ROOT / "outputs" / "baselines" / suite
    log_dir.mkdir(parents=True, exist_ok=True)
    pending: Queue[Job] = Queue()
    for job in jobs:
        pending.put(job)
    failed: list[str] = []

    def worker(gpu: str) -> None:
        while True:
            try:
                job = pending.get_nowait()
            except Empty:
                return
            run_id = f"{job.model}_{job.name}"
            done = log_dir / f"{run_id}.completed"
            if done.exists():
                print(f"[gpu {gpu}] skip {run_id} (completed)", flush=True)
                continue
            print(f"[gpu {gpu}] start {run_id}", flush=True)
            environment = os.environ | {
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "XLA_PYTHON_CLIENT_MEM_FRACTION": memory_fraction,
            }
            with (log_dir / f"{run_id}.log").open("w") as log:
                result = subprocess.run(
                    [*job.command(suite=suite, wandb=wandb), "--gpu", gpu],
                    cwd=PROJECT_ROOT,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if result.returncode == 0:
                done.touch()
            else:
                failed.append(run_id)
            print(f"[gpu {gpu}] exit {result.returncode} {run_id}", flush=True)

    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        list(pool.map(worker, gpus))

    if failed:
        print("Failed jobs (rerun the same command to retry):", *failed, sep="\n  ")
    return int(bool(failed))


def _csv(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=("tune", "final"))
    parser.add_argument("--gpus", type=_csv, required=True, help="e.g. 0,1,2,3")
    parser.add_argument("--execute", action="store_true", help="Actually launch the jobs.")
    parser.add_argument("--suite", default=None)
    parser.add_argument("--models", type=_csv, default=BASELINES)
    parser.add_argument("--problems", type=_csv, default=PROBLEMS)
    parser.add_argument("--seeds", type=_csv, default=tuple(map(str, SEEDS)))
    parser.add_argument("--fno-optimizer", choices=FNO_TUNE_GRID["optimizer"])
    parser.add_argument("--fno-lr")
    parser.add_argument("--fno-backprop", type=int)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--memory-fraction", default="0.85")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    suite = args.suite or f"baselines_{args.stage}_v1"
    if args.stage == "tune":
        jobs = tune_jobs(suite)
    else:
        choice = (args.fno_optimizer, args.fno_lr, args.fno_backprop)
        jobs = final_jobs(
            suite,
            models=args.models,
            problems=args.problems,
            seeds=tuple(map(int, args.seeds)),
            fno_choice=None if None in choice else choice,
        )

    if not args.execute:
        for job in jobs:
            print(shlex.join(job.command(suite=suite, wandb=not args.no_wandb)))
        print(f"\n{len(jobs)} jobs. Nothing launched; add --execute to run them.")
        return 0

    return run_queue(
        jobs,
        gpus=args.gpus,
        suite=suite,
        wandb=not args.no_wandb,
        memory_fraction=args.memory_fraction,
    )


if __name__ == "__main__":
    raise SystemExit(main())
