from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import cloudpickle
import jax.numpy as jnp
import numpy as np
import pandas as pd
from tabulate import tabulate
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples.utils.evaluation import evaluate_model, make_dataloader, make_eval_time, predict_model
from examples.utils.model_ids import (
    NETWORK_PREFIXES,
    model_path_from_id,
    parse_model_id,
    saved_model_ids,
)
from examples.utils.problem_specs import PROBLEM_SPECS, ProblemSpec, get_problem_spec
from gukno.utils.device_selection import non_negative_int
from gukno.utils.plotting import plot_error_metrics, plot_predictions


DISPLAY_NAMES = {
    "eno": "ENO",
    "fno_continuous": "FNO",
    "fno_stepper": "FNO Stepper",
    "unet_stepper": "U-Net Stepper",
    "hnko": "HNKO",
    "kno": "KNO",
    "gukno": "GUKNO",
    "pdetransformer": "PDETransformer",
}
NETWORK_ALIASES = {
    "fno": "fno_stepper",
    "pde-transformer": "pdetransformer",
}
PDETRANSFORMER_CHECKPOINT_ROOT = PROJECT_ROOT / "baselines" / "checkpoints" / "pdetransformer"
PDETRANSFORMER_DEFAULT_SPATIAL_SKIPS = 1
PDETRANSFORMER_DEFAULT_TEMPORAL_SKIPS = 1


def _canonical_network(network: str):
    return NETWORK_ALIASES.get(network, network)


def _parse_steps(value: str | None):
    if value is None or value == "all":
        return value
    return int(value)


def _pdetransformer_checkpoint_path(model_id: str) -> Path:
    run_dir = PDETRANSFORMER_CHECKPOINT_ROOT / model_id
    for filename in ("best.ckpt", "last.ckpt"):
        path = run_dir / filename
        if path.exists():
            return path
    return run_dir / "best.ckpt"


def _discover_pdetransformer_model_ids(problem: str) -> list[str]:
    if not PDETRANSFORMER_CHECKPOINT_ROOT.exists():
        return []

    model_ids = set()
    for path in PDETRANSFORMER_CHECKPOINT_ROOT.glob(f"pdetransformer_{problem}_*/*.ckpt"):
        model_ids.add(path.parent.name)
    return sorted(model_ids)


@lru_cache(maxsize=None)
def _checkpoint_hparams(path: str) -> dict:
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return checkpoint.get("hyper_parameters", {})


def _pdetransformer_hparam(path: Path, name: str):
    return _checkpoint_hparams(str(path)).get(name)


def _resolve_pdetransformer_loader_hparam(
    models: list[tuple[str, str, Path]] | None,
    name: str,
    default: int,
) -> int | None:
    if models is None:
        return None

    paths = [path for network, _, path in models if network == "pdetransformer"]
    if not paths:
        return None

    values = {
        int(value)
        for path in paths
        if (value := _pdetransformer_hparam(path, name)) is not None
    }
    if len(values) > 1:
        raise ValueError(
            f"PDETransformer checkpoints disagree on {name}: {sorted(values)}. "
            f"Pass --{name} explicitly."
        )
    if values:
        return next(iter(values))
    return default


def _model_display_name(network: str, model_id: str, counts: Counter):
    if counts.get(network, 0) > 1:
        return model_id
    return DISPLAY_NAMES.get(network, network.upper().replace("_", " "))


def _resolve_model_specs(args) -> list[tuple[str, str, Path]]:
    model_ids = []
    if args.models:
        for model_or_network in args.models:
            try:
                parse_model_id(model_or_network)
                model_ids.append(model_or_network)
                continue
            except ValueError:
                pass

            network = _canonical_network(model_or_network)
            if network == "pdetransformer":
                matched_ids = _discover_pdetransformer_model_ids(args.problem)
            else:
                matched_ids = saved_model_ids(
                    PROJECT_ROOT, f"{network}_{args.problem}_*"
                )
            if not matched_ids:
                raise ValueError(
                    f"'{model_or_network}' is neither a model id nor a network with saved "
                    f"models for problem '{args.problem}'."
                )
            model_ids.extend(matched_ids)
    else:
        for network in args.networks:
            network = _canonical_network(network)
            if network == "pdetransformer":
                model_ids.extend(_discover_pdetransformer_model_ids(args.problem))
            else:
                model_ids.extend(
                    saved_model_ids(PROJECT_ROOT, f"{network}_{args.problem}_*")
                )

    if not model_ids:
        raise ValueError("No models specified or discovered.")

    resolved = []
    for model_id in model_ids:
        network, problem, _ = parse_model_id(model_id)
        if problem != args.problem:
            print(
                f"Warning: Model '{model_id}' is for problem '{problem}', "
                f"expected '{args.problem}'. Skipping."
            )
            continue

        if network == "pdetransformer":
            path = _pdetransformer_checkpoint_path(model_id)
        else:
            path = model_path_from_id(PROJECT_ROOT, model_id)
        if not path.exists():
            raise ValueError(f"Model not found: {path}")
        resolved.append((network, model_id, path))

    if not resolved:
        raise ValueError(f"No valid models found for problem '{args.problem}'.")
    return resolved


def _load_model(network: str, path: Path):
    if network == "pdetransformer":
        from baselines.pdetransformer_adapter import load_lightning_module

        return load_lightning_module(path)

    if path.suffix == ".json":
        from examples.utils.model_io import load_model_export

        # Fails if the reference predictions are not reproduced.
        return load_model_export(path)

    with path.open("rb") as fh:
        model = cloudpickle.load(fh)
    if hasattr(model, "eval"):
        model.eval()
    return model


def _batch_size(args) -> int:
    if args.batch_size is not None:
        return args.batch_size
    # One ZK high-resolution trajectory is about 0.54 GB.
    if (args.problem, args.split) == ("zk", "highdef_test"):
        return 1
    return 15


def _make_loader_args(args, models: list[tuple[str, str, Path]] | None = None):
    spatial_skips = args.spatial_skips
    if spatial_skips is None:
        spatial_skips = _resolve_pdetransformer_loader_hparam(
            models,
            "spatial_skips",
            PDETRANSFORMER_DEFAULT_SPATIAL_SKIPS,
        )

    temporal_skips = args.temporal_skips
    if temporal_skips is None:
        temporal_skips = _resolve_pdetransformer_loader_hparam(
            models,
            "temporal_skips",
            PDETRANSFORMER_DEFAULT_TEMPORAL_SKIPS,
        )

    return {
        "problem": args.problem,
        "split": args.split,
        "batch_size": _batch_size(args),
        "steps": _parse_steps(args.steps),
        "spatial_skips": spatial_skips,
        "temporal_skips": temporal_skips,
        "seed": args.seed,
    }


def _evaluate_models(args, aggregate_values: bool):
    models = _resolve_model_specs(args)
    spec = get_problem_spec(args.problem)
    t_end = spec.t_end_for_split(args.split)
    counts = Counter(network for network, _, _ in models)
    loader_args = _make_loader_args(args, models)
    results = {}

    use_tqdm = not getattr(args, "no_tqdm", False)
    model_iter = tqdm(models, desc="Models", leave=True) if use_tqdm else models
    for network, model_id, path in model_iter:
        display_name = _model_display_name(network, model_id, counts)
        print(f"Evaluating {display_name}...")
        try:
            model = _load_model(network, path)
            dataloader = make_dataloader(**loader_args)
            results[display_name] = evaluate_model(
                model,
                dataloader,
                problem=args.problem,
                aggregate_values=aggregate_values,
                use_tqdm=use_tqdm,
                max_batches=args.max_batches,
                t_end=t_end,
            )
        except Exception as e:
            print(f"Warning: Evaluation failed for {display_name}: {e}")

    return results


def command_table(args):
    results = _evaluate_models(args, aggregate_values=True)
    if not results:
        print("No models were successfully evaluated.")
        return
    df = pd.DataFrame(results)

    def format_row(row):
        min_val = row.min()
        return [f"\033[1;32m{v:.4f}\033[0m" if v == min_val else f"{v:.4f}" for v in row]

    formatted = df.apply(format_row, axis=1).tolist()
    rows = [[df.index[i]] + formatted[i] for i in range(len(df))]
    print(tabulate(rows, headers=["Metric", *df.columns], tablefmt="simple"))

    if args.latex:
        tables_dir = PROJECT_ROOT / "examples" / "tables"
        tables_dir.mkdir(parents=True, exist_ok=True)
        latex_path = Path(args.latex)
        latex_name = f"{latex_path.stem}_{args.split}{latex_path.suffix}"
        tex_file = _non_overwriting_path(tables_dir / latex_name)
        df.style.format("{:.3f}").highlight_min(
            props="textcolor{cyan}:--rwrap;",
            axis=1,
        ).to_latex(tex_file, hrules=True)
        print(f"Saved table to {tex_file}")


def command_plot_error(args):
    results = _evaluate_models(args, aggregate_values=False)
    if not results:
        print("No models were successfully evaluated.")
        return
    first_metrics = next(iter(results.values()))
    horizon = len(next(iter(first_metrics.values())))
    spec = get_problem_spec(args.problem)
    t = jnp.linspace(0.0, spec.t_end_for_split(args.split), horizon + 1)[1:]

    fig = plot_error_metrics(t, results)

    _save_figure(fig, args.output or f"examples/figs/{args.problem}_errors_{args.split}.pdf")


def _select_sample(dataloader, sample_idx: int):
    seen = 0
    iterator = iter(dataloader)
    try:
        for batch in iterator:
            u0, u = batch
            batch_size = u0.shape[0]
            if seen <= sample_idx < seen + batch_size:
                local_idx = sample_idx - seen
                return u0[local_idx : local_idx + 1], u[local_idx : local_idx + 1]
            seen += batch_size
    finally:
        if hasattr(iterator, "close"):
            iterator.close()
    raise IndexError(f"sample_idx={sample_idx} is outside the dataloader.")


def _predict_sample(args, spec: ProblemSpec):
    models = _resolve_model_specs(args)
    loader = make_dataloader(**_make_loader_args(args, models))
    u0, u = _select_sample(loader, args.sample_idx)
    t = make_eval_time(u, spec.t_end_for_split(args.split))

    inv_standardize_fn = spec.make_inv_standardize_fn()
    target = inv_standardize_fn(u)
    predictions = {}

    counts = Counter(network for network, _, _ in models)
    for network, model_id, path in models:
        display_name = _model_display_name(network, model_id, counts)
        print(f"Predicting {display_name}...")
        try:
            model = _load_model(network, path)
            pred = predict_model(model, u0, t, target_shape=u.shape)
            predictions[display_name] = inv_standardize_fn(pred)
        except Exception as e:
            print(f"Warning: Prediction failed for {display_name}: {e}")

    return t, target, predictions


def command_plot_pred(args):
    spec = get_problem_spec(args.problem)
    t, target, predictions = _predict_sample(args, spec)
    if not predictions:
        print("No models were successfully evaluated.")
        return
    print(f"Plotting predictions for sample {args.sample_idx}...")
    #print(f"Predictions shapes: ")
    fig = plot_predictions(
        spec,
        t,
        target,
        predictions,
        plot_type=args.plot_type,
        time_idx=args.time_idx,
        channel=args.channel,
    )

    _save_figure(fig, args.output or f"examples/figs/{args.problem}_predictions_{args.split}.pdf")


def _non_overwriting_path(path: Path) -> Path:
    """Return a path that won't overwrite an existing file.

    If `path` exists, append a timestamp (and a counter if needed) before the
    extension.
    """

    if not path.exists():
        return path

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = path.with_name(f"{path.stem}_{ts}{path.suffix}")
    if not candidate.exists():
        return candidate

    i = 1
    while True:
        candidate = path.with_name(f"{path.stem}_{ts}_{i}{path.suffix}")
        if not candidate.exists():
            return candidate
        i += 1


def _save_figure(fig, output):
    output = Path(output)
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output = _non_overwriting_path(output)
    fig.savefig(output, dpi=300)
    print(f"Saved figure to {output}")


def add_common_args(parser):
    parser.add_argument("--problem", required=True, choices=sorted(PROBLEM_SPECS))
    parser.add_argument("--models", nargs="+", default=None)
    parser.add_argument("--networks", nargs="+", default=list(NETWORK_PREFIXES))
    parser.add_argument(
        "--split",
        default="validation",
        choices=["train", "validation", "long_test", "highdef_test"],
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Evaluation batch size (default: 15, or 1 for ZK highdef_test).",
    )
    parser.add_argument("--steps", default=None, help="Dataloader target length, or 'all'.")
    parser.add_argument("--spatial_skips", type=int, default=None)
    parser.add_argument("--temporal_skips", type=int, default=None)
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--seed", type=non_negative_int, default=0)
    parser.add_argument("--no_tqdm", action="store_true", help="Disable tqdm progress bars.")
    parser.add_argument(
        "--use_tqdm",
        action="store_false",
        dest="no_tqdm",
        help="Deprecated: tqdm is enabled by default; use --no_tqdm to disable.",
    )


def build_parser():
    parser = argparse.ArgumentParser(description="Evaluate and plot PDE model results.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    table = subparsers.add_parser("table", help="Evaluate models and print a metric table.")
    add_common_args(table)
    table.add_argument("--latex", default=None, help="Optional output filename under examples/tables.")
    table.set_defaults(func=command_table)

    plot_error = subparsers.add_parser("plot-error", help="Plot error metrics over time.")
    add_common_args(plot_error)
    plot_error.add_argument("--output", default=None)
    plot_error.set_defaults(func=command_plot_error)

    plot_pred = subparsers.add_parser("plot-pred", help="Plot predictions for one sample.")
    add_common_args(plot_pred)
    plot_pred.add_argument("--sample_idx", type=int, default=0)
    plot_pred.add_argument("--plot_type", "--plot-type", default="auto", choices=["auto", "final_prediction", "trajectory"])
    plot_pred.add_argument("--time_idx", type=int, default=-1)
    plot_pred.add_argument("--channel", type=int, default=0)
    plot_pred.add_argument("--output", default=None)
    plot_pred.set_defaults(func=command_plot_pred)

    return parser


def main(argv=None):
    os.chdir(PROJECT_ROOT)
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
