from __future__ import annotations

import argparse
import cloudpickle
import os
import sys
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Callable

import jax
import numpy as np
from flax import nnx

from examples.utils.args_utils import add_config_args, load_selected_config, update_config_from_args
from examples.utils.evaluation import evaluate_model, make_eval_time, predict_model
from examples.utils.model_ids import normalize_run_name
from examples.utils.problem_specs import get_problem_spec
from examples.utils.wandb_utils import get_wandb_tags
from gukno.utils.plotting import plot_predictions


PROJECT_ROOT = Path(__file__).resolve().parents[2]

METRIC_NAME_ALIASES = {
    r"$L^2$": "l2",
    r"$H^1$": "h1",
    r"$\mathcal{F}^\text{low}$": "fourier_low",
    r"$\mathcal{F}^\text{high}$": "fourier_high",
    r"$\mathcal{H}$": "H",
    r"$\mathcal{N}$": "N",
    r"$\mathcal{M}$": "M",
}


LOSS_MODULES = {
    "eno": "baselines.loss_fns_eno",
    "fno_stepper": "baselines.loss_fns_fno_stepper",
    "hnko": "baselines.loss_fns_hnko",
    "gukno": "gukno.loss_fns.loss_fns_gukno",
    "gukno_function": "gukno.loss_fns.loss_fns_gukno",
    "gukno_vector": "gukno.loss_fns.loss_fns_gukno",
    "gukno_combined": "gukno.loss_fns.loss_fns_gukno",
    "igukno": "gukno.loss_fns.loss_fns_gukno",
    "gukno2": "gukno.loss_fns.loss_fns_gukno2",
}

MPKNO_FAMILY_MODELS = {
    "gukno",
    "gukno_function",
    "gukno_vector",
    "gukno_combined",
    "igukno",
}


@dataclass(frozen=True)
class TrainSelection:
    problem: str
    model: str


def canonical_model_name(model: str) -> str:
    aliases = {
        "fno": "fno_stepper",
    }
    return aliases.get(model, model)


def add_train_args(parser: argparse.ArgumentParser, config, default_config_name: str):
    parser.add_argument("--problem", required=True, help="Problem name, e.g. kdv, nls, ce, sw, zk.")
    parser.add_argument("--model", required=True, help="Model name, e.g. fno_stepper, hnko, gukno, eno.")
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default=str(PROJECT_ROOT / "checkpoints"),
        help="Directory used for saving checkpoints.",
    )
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--num_steps", type=int, default=None)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--load_step", type=int, default=None)
    parser.add_argument("--koopman_matrix_type", type=str, default=None)
    parser.add_argument(
        "--config",
        type=str,
        default=default_config_name,
        help="Config module name in the root configs directory (default: <model>).",
    )
    add_config_args(parser, config)


def parse_train_args(argv=None):
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--model", default="fno_stepper")
    known, _ = pre_parser.parse_known_args(argv)
    default_config_name = canonical_model_name(known.model)
    config = load_selected_config(argv, default_config_name)

    parser = argparse.ArgumentParser(description="Train a JAX/Flax PDE model.")
    add_train_args(parser, config, default_config_name)
    args = parser.parse_args(argv)
    args.model = canonical_model_name(args.model)
    return args, config


def prepare_config(config, args, problem_spec):
    update_config_from_args(config, args)
    if args.num_steps is not None:
        config.num_steps = args.num_steps

    if args.model in {"fno_stepper", "hnko"} | MPKNO_FAMILY_MODELS:
        config.dataloader.num_steps = config.loss_fn.koopman_steps * config.loss_fn.repeat_steps

    if problem_spec.grad_accum_batch_size is not None:
        config.optim.grad_accum_steps = config.dataloader.batch_size // problem_spec.grad_accum_batch_size
        config.dataloader.batch_size = problem_spec.grad_accum_batch_size

    if args.model in {"fno_stepper", "hnko"} | MPKNO_FAMILY_MODELS:
        if getattr(config.arch, "dt", None) is None:
            config.arch.dt = problem_spec.train_dt

    if args.model in MPKNO_FAMILY_MODELS:
        if getattr(config.arch, "dt_koop", None) is None:
            config.arch.dt_koop = config.loss_fn.koopman_steps * config.arch.dt

    if args.dry_run:
        config.checkpointing.enabled = False
        config.checkpointing.load = False
        config.wandb.enabled = False
        config.pickle = False

    config.wandb.project = problem_spec.wandb_project or problem_spec.name
    config.wandb.tags = get_wandb_tags(config)


def make_dataloaders_fn(problem_spec, model: str) -> Callable:
    def _create_dataloaders(config):
        dataloader_config = config.dataloader
        if model == "eno":
            if not problem_spec.eno_supported:
                raise ValueError(f"ENO is not configured for problem '{problem_spec.name}'.")
            module = problem_spec.eno_dataloaders_module
            return (
                module.get_dataloaders(
                    split="train",
                    batch_size=dataloader_config.batch_size,
                    noise=getattr(dataloader_config, "noise", 0.0),
                ),
                module.get_dataloaders(split="validation", batch_size=dataloader_config.batch_size),
            )

        module = problem_spec.dataloaders_module
        return (
            module.get_dataloaders(
                split="train",
                batch_size=dataloader_config.batch_size,
                steps=dataloader_config.num_steps,
                noise=getattr(dataloader_config, "noise", 0.0),
            ),
            module.get_dataloaders(
                split="validation",
                batch_size=dataloader_config.batch_size,
                steps=dataloader_config.num_steps,
            ),
        )

    return _create_dataloaders


def make_evaluate_model_fn(problem_spec, model: str):
    if model == "eno":
        return None
    validation_steps = problem_spec.validation_steps
    if validation_steps is None:
        return None

    def _evaluate(m):
        module = problem_spec.dataloaders_module
        val_full_traj = module.get_dataloaders(
            split="validation",
            batch_size=15,
            steps=validation_steps,
        )
        return evaluate_model(
            m,
            val_full_traj,
            problem=problem_spec.name,
            use_tqdm=True,
            aggregate_values=True,
            t_end=problem_spec.t_end_for_split("validation"),
        )

    return _evaluate


def _metric_key(metric_name: str) -> str:
    return METRIC_NAME_ALIASES.get(metric_name, metric_name)


def _make_final_eval_fn(problem_spec, model: str, config, *, split: str):
    if getattr(config.training, "count_params", False):
        return None

    eval_split = split
    t_end = problem_spec.t_end_for_split(eval_split)

    batch_size = config.dataloader.batch_size

    def _evaluate(m, *, aggregate_values: bool):
        dataloader = problem_spec.dataloaders_module.get_dataloaders(
            split=eval_split,
            batch_size=batch_size,
            steps="all",
        )
        metrics = evaluate_model(
            m,
            dataloader,
            problem=problem_spec,
            aggregate_values=aggregate_values,
            use_tqdm=False,
            t_end=t_end,
            prediction_mode="call" if model in MPKNO_FAMILY_MODELS else "inference",
            prediction_kwargs={"koopman_steps": config.loss_fn.koopman_steps}
            if model in MPKNO_FAMILY_MODELS
            else None,
        )
        sanitized_metrics = {_metric_key(k): v for k, v in metrics.items()}
        if aggregate_values:
            return sanitized_metrics

        horizon = len(next(iter(sanitized_metrics.values())))
        t = np.linspace(0.0, t_end, horizon + 1)[1:]
        return t, sanitized_metrics

    return _evaluate


def make_validation_eval_fn(problem_spec, model: str, config):
    return _make_final_eval_fn(problem_spec, model, config, split="validation")


def _make_final_plot_fn(problem_spec, model: str, config, *, split: str):
    if getattr(config.training, "count_params", False):
        return None
    if problem_spec.spatial_dims != 1:
        return None

    eval_split = split
    t_end = problem_spec.t_end_for_split(eval_split)

    batch_size = config.dataloader.batch_size

    def _plot(m):
        if not hasattr(m, "inference"):
            raise AttributeError(
                f"Final evaluation plots require model '{model}' to expose inference(u0, t)."
            )

        dataloader = problem_spec.dataloaders_module.get_dataloaders(
            split=eval_split,
            batch_size=batch_size,
            steps="all",
        )
        iterator = iter(dataloader)
        try:
            u0, u = jax.device_put(next(iterator))
        finally:
            if hasattr(iterator, "close"):
                iterator.close()

        sample_t = make_eval_time(u, t_end)
        preds = predict_model(m, u0, sample_t, target_shape=u.shape)
        inv_standardize_fn = problem_spec.make_inv_standardize_fn()
        target = inv_standardize_fn(u)
        pred = inv_standardize_fn(preds)
        predictions = {model: pred}
        return {
            "prediction": plot_predictions(
                problem_spec,
                sample_t,
                target,
                predictions,
                plot_type="trajectory",
                channel=0,
            ),
        }

    return _plot


def make_validation_plot_fn(problem_spec, model: str, config):
    if model in MPKNO_FAMILY_MODELS:
        return None
    return _make_final_plot_fn(problem_spec, model, config, split="validation")


def get_loss_fn_for_model(model: str):
    try:
        module_name = LOSS_MODULES[model]
    except KeyError as exc:
        supported = ", ".join(sorted(LOSS_MODULES))
        raise ValueError(f"Unknown model '{model}'. Supported models: {supported}") from exc
    return import_module(module_name).get_loss_fn


def run_training(argv=None):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    args, config = parse_train_args(argv)
    problem_spec = get_problem_spec(args.problem)
    prepare_config(config, args, problem_spec)

    from examples.utils.model_factories import get_model_factory

    factory = get_model_factory(args.model)
    from gukno.training import train_experiment

    def create_model_fn(arch_config):
        return factory(
            problem_spec,
            arch_config,
            rngs=nnx.Rngs(params=config.seed, dropout=config.seed + 1),
        )

    run_name = normalize_run_name(args.model, problem_spec.name, args.run_name)
    model, resolved_run_name = train_experiment(
        config,
        checkpoint_dir=args.checkpoint_dir,
        run_name=run_name,
        create_model_fn=create_model_fn,
        create_dataloaders_fn=make_dataloaders_fn(problem_spec, args.model),
        get_loss_fn=get_loss_fn_for_model(args.model),
        load_step=args.load_step,
        validation_eval_fn=make_validation_eval_fn(problem_spec, args.model, config),
        validation_plot_fn=make_validation_plot_fn(problem_spec, args.model, config),
        #evaluate_model_fn=make_evaluate_model_fn(problem_spec, args.model),
    )

    if config.pickle:
        save_path = PROJECT_ROOT / "models" / f"{resolved_run_name}.pkl"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with save_path.open("wb") as fh:
            cloudpickle.dump(model, fh)

    return model, resolved_run_name
