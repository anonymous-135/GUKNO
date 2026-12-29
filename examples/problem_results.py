#!/usr/bin/env python3
"""Generate all results for a specified problem.

This combines the per-problem result scripts into one. It discovers saved
models (both .pkl and pdetransformer checkpoints) and runs the three result
types (table, plot-error, plot-pred) by invoking examples/results.py.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from gukno.utils.device_selection import non_negative_int

# PROJECT_ROOT should point to the repository root (one level above examples/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PDETRANSFORMER_CHECKPOINT_ROOT = PROJECT_ROOT / "baselines" / "checkpoints" / "pdetransformer"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples.utils.model_ids import saved_model_ids  # noqa: E402

# Problems supported by the repository
PROBLEMS = ["ce", "kdv", "nls", "sw", "zk"]
# PDETransformer is only available for these problems
PDETRANSFORMER_PROBLEMS = {"ce", "sw", "zk"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate results for a PDE problem.")
    parser.add_argument("--problem", required=True, choices=PROBLEMS)
    parser.add_argument("--split", default="validation", choices=["train", "validation", "long_test", "highdef_test"])
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--steps", default=None, help="Dataloader target length, or 'all'.")
    parser.add_argument("--spatial_skips", type=int, default=None)
    parser.add_argument("--temporal_skips", type=int, default=None)
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--seed", type=non_negative_int, default=0)
    parser.add_argument("--no_tqdm", action="store_true", help="Disable tqdm progress bars.")
    parser.add_argument("--use_tqdm", action="store_false", dest="no_tqdm", help="Deprecated: tqdm is enabled by default; use --no_tqdm to disable.")

    # table-specific: default to LaTeX output
    parser.add_argument("--latex", default=None, help="Output filename under examples/tables. If omitted a sensible default is used.")

    # plot-error-specific
    parser.add_argument("--error_output", default=None, help="Output path for plot-error.")

    # plot-pred-specific
    parser.add_argument("--pred_output", default=None, help="Output path for plot-pred.")
    parser.add_argument("--sample_idx", type=int, default=0)
    parser.add_argument("--plot_type", "--plot-type", default="auto", choices=["auto", "final_prediction", "trajectory"])
    parser.add_argument("--time_idx", type=int, default=-1)
    parser.add_argument("--channel", type=int, default=0)

    return parser


def _model_names_for_problem(problem: str) -> list[str]:
    names = [
        f"gukno_{problem}_final",
        f"fno_stepper_{problem}_final",
        f"hnko_{problem}_final",
        f"eno_{problem}_final",
    ]
    if problem in PDETRANSFORMER_PROBLEMS:
        names.append(f"pdetransformer_{problem}_final")
    return names


def _check_models_for_problem(problem: str) -> list[str]:
    models_dir = PROJECT_ROOT / "models"
    existing = []

    # First, discover saved models matching the pattern *_{problem}_*
    if models_dir.exists():
        existing.extend(saved_model_ids(PROJECT_ROOT, f"*_{problem}_*"))

    # Next, discover PDETransformer checkpoint runs (each run is a directory)
    if PDETRANSFORMER_CHECKPOINT_ROOT.exists():
        for ckpt in sorted(PDETRANSFORMER_CHECKPOINT_ROOT.glob(f"pdetransformer_{problem}_*/*")):
            # ckpt is a file like .../pdetransformer_{problem}_{run}/best.ckpt
            run_dir = ckpt.parent
            if run_dir.name not in existing:
                existing.append(run_dir.name)

    # If nothing found, fall back to the conservative list (for nicer warnings)
    if not existing:
        for model_name in _model_names_for_problem(problem):
            print(f"Warning: Model {model_name} does not exist, skipping.", file=sys.stderr)

    return existing


def _build_common_args(args: argparse.Namespace) -> list[str]:
    cmd = ["--problem", args.problem, "--models", *args.models]
    if args.split != "validation":
        cmd.extend(["--split", args.split])
    if args.batch_size is not None:
        cmd.extend(["--batch_size", str(args.batch_size)])
    if args.steps is not None:
        cmd.extend(["--steps", args.steps])
    if args.spatial_skips is not None:
        cmd.extend(["--spatial_skips", str(args.spatial_skips)])
    if args.temporal_skips is not None:
        cmd.extend(["--temporal_skips", str(args.temporal_skips)])
    if args.max_batches is not None:
        cmd.extend(["--max_batches", str(args.max_batches)])
    cmd.extend(["--seed", str(args.seed)])
    if args.no_tqdm:
        cmd.append("--no_tqdm")
    return cmd


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    # set a default latex filename if not provided
    if args.latex is None:
        args.latex = f"{args.problem}_results.tex"

    existing = _check_models_for_problem(args.problem)
    if not existing:
        print(f"Error: No models found for problem '{args.problem}'.", file=sys.stderr)
        sys.exit(1)

    # Inject discovered models into namespace so _build_common_args can use them
    args.models = existing
    common = _build_common_args(args)

    RESULT_TYPES = ["table", "plot-error", "plot-pred"]

    for result_type in RESULT_TYPES:
        cmd = ["uv", "run", "examples/results.py", result_type, *common]

        if result_type == "table":
            if args.latex is not None:
                cmd.extend(["--latex", args.latex])
        elif result_type == "plot-error":
            if args.error_output is not None:
                cmd.extend(["--output", args.error_output])
        elif result_type == "plot-pred":
            if args.pred_output is not None:
                cmd.extend(["--output", args.pred_output])
            if args.sample_idx != 0:
                cmd.extend(["--sample_idx", str(args.sample_idx)])
            if args.plot_type != "auto":
                cmd.extend(["--plot_type", args.plot_type])
            if args.time_idx != -1:
                cmd.extend(["--time_idx", str(args.time_idx)])
            if args.channel != 0:
                cmd.extend(["--channel", str(args.channel)])

        print(f"\n=== Running: {' '.join(cmd)} ===\n")
        result = subprocess.run(cmd, cwd=PROJECT_ROOT)
        if result.returncode != 0:
            print(f"Warning: {result_type} exited with code {result.returncode}")


if __name__ == "__main__":
    main()
