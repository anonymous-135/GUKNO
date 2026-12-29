from __future__ import annotations

import argparse
import cloudpickle
import inspect
import logging
import os
import sys
import tempfile
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from examples.utils.args_utils import add_config_args, load_selected_config, update_config_from_args
from examples.utils.evaluation import (
    evaluate_gukno_boundary_metrics,
    evaluate_gukno_rollout_paths,
    evaluate_model,
    make_eval_time,
    predict_gukno_rollout_paths,
    predict_model,
)
from examples.utils.model_ids import normalize_run_name
from examples.utils.problem_specs import get_problem_spec
from examples.utils.wandb_utils import get_wandb_tags
from gukno.utils.device_selection import non_negative_int
from gukno.utils.plotting import (
    plot_predictions,
)
from gukno.utils.rollout_schedules import (
    parse_rollout_compositions,
    rollout_schedule_label,
)
from gukno.utils.run_summary import append_run_summary


logger = logging.getLogger(__name__)


def save_model_pickle(model: nnx.Module, path: str | Path) -> None:
    """Atomically save a final inference model with cloudpickle."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            cloudpickle.dump(model, file)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

METRIC_NAME_ALIASES = {
    r"$L^2$": "l2",
    r"$H^1$": "h1",
    r"$\mathcal{F}^\text{low}$": "fourier_low",
    r"$\mathcal{F}^\text{high}$": "fourier_high",
    r"$\mathcal{H}$": "H",
    r"$\mathcal{N}$": "N",
    r"$\mathcal{M}$": "M",
    r"$\mathcal{P}$": "P",
}


LOSS_FUNCTIONS = {
    "eno": ("baselines.loss_fns_eno", "get_loss_fn"),
    "fno_stepper": ("baselines.loss_fns_fno_stepper", "get_loss_fn"),
    "unet_stepper": ("baselines.loss_fns_fno_stepper", "get_loss_fn"),
    "hnko": ("baselines.loss_fns_hnko", "get_loss_fn"),
    "kno": ("baselines.loss_fns_kno", "get_loss_fn"),
    "gukno": ("gukno.loss_fns.loss_fns_gukno", "loss_fn_gukno"),
}

@dataclass(frozen=True)
class TrainSelection:
    problem: str
    model: str


def _call_with_supported_kwargs(fn, **kwargs):
    """Call a dataloader factory with the subset of arguments it declares."""
    signature = inspect.signature(fn)
    if any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in signature.parameters.values()
    ):
        return fn(**kwargs)
    return fn(
        **{
            name: value
            for name, value in kwargs.items()
            if name in signature.parameters
        }
    )


def canonical_model_name(model: str) -> str:
    aliases = {
        "fno": "fno_stepper",
        "unet": "unet_stepper",
    }
    return aliases.get(model, model)


def default_config_name_for_model(model: str) -> str:
    """Return the maintained default config of a model."""
    return canonical_model_name(model)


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
    parser.add_argument(
        "--seed",
        type=non_negative_int,
        default=config.seed,
        help=f"Random seed for model, data, and training state (default: {config.seed}).",
    )
    parser.add_argument(
        "--gpu",
        type=non_negative_int,
        default=None,
        help="Physical GPU index to expose to this training process.",
    )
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
    default_config_name = default_config_name_for_model(known.model)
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

    if args.model in {"fno_stepper", "gukno", "hnko", "kno", "unet_stepper"}:
        config.dataloader.num_steps = config.loss_fn.koopman_steps * config.loss_fn.repeat_steps

    if (
        problem_spec.grad_accum_batch_size is not None
        and bool(
            getattr(
                config.dataloader,
                "apply_problem_batch_size_cap",
                True,
            )
        )
    ):
        config.optim.grad_accum_steps = config.dataloader.batch_size // problem_spec.grad_accum_batch_size
        config.dataloader.batch_size = problem_spec.grad_accum_batch_size

    if args.model in {"fno_stepper", "gukno", "hnko", "kno", "unet_stepper"}:
        if getattr(config.arch, "dt", None) is None:
            config.arch.dt = problem_spec.train_dt

    # Record the operator that ENO will use in the saved configuration.
    if args.model == "eno" and not getattr(config.arch, "G", ""):
        config.arch.G = problem_spec.eno_operator

    if args.model == "gukno":
        if getattr(config.arch, "dt_koop", None) is None:
            config.arch.dt_koop = config.loss_fn.koopman_steps * config.arch.dt

    if args.dry_run:
        config.checkpointing.enabled = False
        config.checkpointing.load = False
        config.wandb.enabled = False
        config.pickle = False

    config.wandb.project = problem_spec.wandb_project or problem_spec.name
    config.wandb.tags = get_wandb_tags(config)


def configure_compilation_cache(config) -> Path | None:
    """Enable JAX's trusted, host-local persistent compilation cache."""
    cache_dir = str(
        getattr(config.training, "compilation_cache_dir", "")
    ).strip()
    if not cache_dir:
        return None
    cache_path = Path(cache_dir)
    if not cache_path.is_absolute():
        cache_path = PROJECT_ROOT / cache_path
    cache_path.mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", str(cache_path))
    max_size_gb = float(
        getattr(config.training, "compilation_cache_max_size_gb", -1)
    )
    if max_size_gb >= 0:
        jax.config.update(
            "jax_compilation_cache_max_size",
            int(max_size_gb * 1024**3),
        )
    return cache_path


def make_dataloaders_fn(problem_spec, model: str) -> Callable:
    def _create_dataloaders(config):
        dataloader_config = config.dataloader
        validation_batch_size = int(
            getattr(dataloader_config, "validation_batch_size", -1)
        )
        if validation_batch_size <= 0:
            validation_batch_size = int(dataloader_config.batch_size)
        validation_seed = int(
            getattr(dataloader_config, "validation_seed", -1)
        )
        if validation_seed < 0:
            validation_seed = int(config.seed)
        validation_drop_remainder = bool(
            getattr(
                dataloader_config,
                "validation_drop_remainder",
                False,
            )
        )
        if model == "eno":
            if not problem_spec.eno_supported:
                raise ValueError(f"ENO is not configured for problem '{problem_spec.name}'.")
            module = problem_spec.eno_dataloaders_module
            window_steps = int(getattr(config.arch, "time_window_steps", 0) or 0)
            rollout_steps = int(getattr(config.loss_fn, "rollout_steps", 0) or 0)
            return (
                module.get_dataloaders(
                    split="train",
                    batch_size=dataloader_config.batch_size,
                    seed=config.seed,
                    noise=getattr(dataloader_config, "noise", 0.0),
                    window_steps=window_steps,
                    rollout_steps=rollout_steps,
                ),
                module.get_dataloaders(
                    split="validation",
                    batch_size=validation_batch_size,
                    seed=validation_seed,
                    window_steps=window_steps,
                    rollout_steps=rollout_steps,
                    drop_remainder=validation_drop_remainder,
                ),
            )

        module = problem_spec.dataloaders_module
        return (
            _call_with_supported_kwargs(
                module.get_dataloaders,
                split="train",
                batch_size=dataloader_config.batch_size,
                seed=config.seed,
                steps=dataloader_config.num_steps,
                noise=getattr(dataloader_config, "noise", 0.0),
            ),
            _call_with_supported_kwargs(
                module.get_dataloaders,
                split="validation",
                batch_size=validation_batch_size,
                seed=validation_seed,
                steps=dataloader_config.num_steps,
                drop_remainder=validation_drop_remainder,
            ),
        )

    return _create_dataloaders


def make_gram_calibration_dataloader_fn(problem_spec) -> Callable:
    """Create a deterministic finite training-corpus loader for Gram fitting."""
    def _create_calibration_dataloader(config):
        calibration = config.gram_calibration
        source_split = str(calibration.source_split)
        if source_split != "train":
            raise ValueError(
                "Gram calibration must use the training split to avoid "
                "validation or long-test leakage."
            )
        if problem_spec.name not in {"nls", "kdv", "zk"}:
            raise ValueError(
                "Corpus Gram calibration needs the whole-trajectory loader "
                "used for NLS, KdV and ZK."
            )
        return _call_with_supported_kwargs(
            problem_spec.dataloaders_module.get_dataloaders,
            split=source_split,
            batch_size=int(calibration.batch_size),
            seed=int(calibration.seed),
            steps="all",
            noise=0.0,
            drop_remainder=False,
            repeat=False,
            # A seeded, finite shuffle makes a capped calibration subset a
            # reproducible corpus sample rather than a shard-order prefix.
            shuffle=True,
        )

    return _create_calibration_dataloader


def make_evaluate_model_fn(problem_spec, model: str, config):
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
            seed=config.seed,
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


def _select_preferred_rollout_path(
    rollout_metrics,
    preferred_path: str = "block-latent",
):
    """Return the configured primary path used for top-level metrics."""
    if not rollout_metrics:
        raise ValueError("At least one rollout path is required.")
    path_metrics = tuple(rollout_metrics.values())
    metric_names = tuple(path_metrics[0])
    if any(tuple(metrics) != metric_names for metrics in path_metrics[1:]):
        raise ValueError("All rollout paths must expose the same metrics.")
    if preferred_path not in rollout_metrics:
        raise ValueError(
            f"Primary rollout path {preferred_path!r} was not evaluated. "
            f"Available paths: {sorted(rollout_metrics)}."
        )
    return preferred_path, rollout_metrics[preferred_path]


def _make_final_eval_fn(problem_spec, model: str, config, *, split: str):
    if getattr(config.training, "count_params", False):
        return None

    eval_split = split
    t_end = problem_spec.t_end_for_split(eval_split)

    batch_size = config.dataloader.batch_size
    evaluation_config = getattr(config, "evaluation", None)
    preferred_rollout_path = str(
        getattr(evaluation_config, "preferred_rollout_path", "block-latent")
    )
    boundary_instrumentation = bool(
        getattr(evaluation_config, "boundary_instrumentation", False)
    )
    boundary_instrumentation_max_batches = int(
        getattr(
            evaluation_config,
            "boundary_instrumentation_max_batches",
            -1,
        )
    )

    def evaluation_value(name, default):
        if evaluation_config is None:
            return default
        return int(getattr(evaluation_config, name, default))

    rollout_batch_size = evaluation_value(
        "batch_size",
        evaluation_value("highres_batch_size", -1),
    )
    if rollout_batch_size <= 0:
        rollout_batch_size = batch_size

    path_microbatch_sizes = None
    if problem_spec.spatial_dims == 2:
        path_microbatch_sizes = {
            "1-latent": evaluation_value(
                "one_latent_microbatch_size",
                -1,
            ),
            "block-latent": evaluation_value(
                "block_latent_microbatch_size",
                2,
            ),
        }
    eval_koopman_steps = int(
        getattr(config.loss_fn, "eval_koopman_steps", -1)
    )
    if eval_koopman_steps <= 0:
        # ENO is queried continuously and has no Koopman step setting.
        eval_koopman_steps = int(getattr(config.loss_fn, "koopman_steps", 1))
    additional_eval_steps = tuple(
        int(value.strip())
        for value in str(
            getattr(config.loss_fn, "additional_eval_koopman_steps", "")
        ).split(",")
        if value.strip()
    )
    if any(steps <= 0 for steps in additional_eval_steps):
        raise ValueError("Additional evaluation Koopman steps must be positive.")
    evaluation_steps = tuple(
        dict.fromkeys((eval_koopman_steps, *additional_eval_steps))
    )

    def _evaluate(m, *, aggregate_values: bool):
        sanitized_metrics = {}
        preferred_path = None
        boundary_metadata = {}
        if model == "gukno" and problem_spec.spatial_dims in (1, 2):
            dataloader = problem_spec.dataloaders_module.get_dataloaders(
                split=eval_split,
                batch_size=rollout_batch_size,
                steps="all",
                drop_remainder=False,
                seed=int(config.seed),
            )
            raw_rollout_metrics = evaluate_gukno_rollout_paths(
                m,
                dataloader,
                problem=problem_spec,
                block_dt=(
                    _max_training_rollout_block_steps(config.loss_fn)
                    * float(m.dt)
                ),
                aggregate_values=aggregate_values,
                use_tqdm=True,
                t_end=t_end,
                resolution_factor=1,
                path_microbatch_sizes=path_microbatch_sizes,
                path_names=("block-latent", "1-latent"),
                phase_bands=evaluation_value("fourier_phase_bands", 0),
            )
            rollout_metrics = {
                path_name: {
                    _metric_key(metric_name): values
                    for metric_name, values in metrics.items()
                }
                for path_name, metrics in raw_rollout_metrics.items()
            }
            sanitized_metrics.update(
                {
                    f"rollout/{path_name.replace('-', '_')}/{metric_name}": values
                    for path_name, metrics in rollout_metrics.items()
                    for metric_name, values in metrics.items()
                }
            )
            preferred_path, preferred_metrics = _select_preferred_rollout_path(
                rollout_metrics,
                preferred_path=preferred_rollout_path,
            )
            sanitized_metrics.update(preferred_metrics)
            if boundary_instrumentation and not aggregate_values:
                boundary_dataloader = (
                    problem_spec.dataloaders_module.get_dataloaders(
                        split=eval_split,
                        batch_size=rollout_batch_size,
                        steps="all",
                        drop_remainder=False,
                        seed=int(config.seed),
                    )
                )
                raw_boundary_metrics = evaluate_gukno_boundary_metrics(
                    m,
                    boundary_dataloader,
                    block_steps=_training_boundary_block_steps(
                        config.loss_fn
                    ),
                    use_tqdm=True,
                    max_batches=(
                        None
                        if boundary_instrumentation_max_batches <= 0
                        else boundary_instrumentation_max_batches
                    ),
                )
                boundary_metadata.update(
                    {
                        f"boundary/{key}": value
                        for key, value in raw_boundary_metrics.items()
                    }
                )
        else:
            for steps in evaluation_steps:
                dataloader = problem_spec.dataloaders_module.get_dataloaders(
                    split=eval_split,
                    batch_size=batch_size,
                    steps="all",
                    drop_remainder=False,
                    seed=int(config.seed),
                )
                metrics = evaluate_model(
                    m,
                    dataloader,
                    problem=problem_spec,
                    aggregate_values=aggregate_values,
                    use_tqdm=True,
                    t_end=t_end,
                )
                suffix = "" if steps == eval_koopman_steps else f"_k{steps}"
                sanitized_metrics.update(
                    {
                        f"{_metric_key(key)}{suffix}": value
                        for key, value in metrics.items()
                    }
                )
        if aggregate_values:
            return sanitized_metrics

        horizon = len(next(iter(sanitized_metrics.values())))
        t = np.linspace(0.0, t_end, horizon + 1)[1:]
        metadata = (
            {"preferred_inference_path": preferred_path}
            if preferred_path is not None
            else {}
        )
        metadata.update(boundary_metadata)
        return t, sanitized_metrics, metadata

    return _evaluate


def make_validation_eval_fn(problem_spec, model: str, config):
    return _make_final_eval_fn(problem_spec, model, config, split="validation")


def _max_training_rollout_block_steps(loss_config) -> int:
    return max(_active_training_rollout_block_steps(loss_config))


def _active_training_rollout_block_steps(loss_config) -> tuple[int, ...]:
    """Return distinct block sizes from rollout paths with nonzero weight."""
    koopman_steps = int(loss_config.koopman_steps)
    repeat_steps = int(loss_config.repeat_steps)
    total_steps = koopman_steps * repeat_steps
    schedules = parse_rollout_compositions(
        getattr(loss_config, "rollout_paths", ""),
        total_steps=total_steps,
    )
    if not schedules:
        return (koopman_steps,)

    weights = [
        max(
            loss_config.weights[
                f"physical_prediction_loss_path_{rollout_schedule_label(schedule)}"
            ],
            loss_config.weights[
                f"koopman_prediction_loss_path_{rollout_schedule_label(schedule)}"
            ],
        )
        for schedule in schedules
    ]
    active_blocks = {
        int(block)
        for schedule, weight in zip(schedules, weights, strict=True)
        if weight > 0.0
        for block in schedule
    }
    if not active_blocks:
        raise ValueError("At least one rollout path must have positive weight.")
    return tuple(sorted(active_blocks))


def _training_boundary_block_steps(loss_config) -> tuple[int, ...]:
    """Include the one-step deployment control with every trained interval."""
    return tuple(sorted({1, *_active_training_rollout_block_steps(loss_config)}))


def _rollout_plot_titles(block_steps: int):
    return {
        "block-latent": f"block-latent\ndt_koop = {block_steps} dt",
        "1-latent": "1-latent\ndt_koop = 1 dt",
    }


def _make_final_plot_fn(problem_spec, model: str, config, *, split: str):
    if getattr(config.training, "count_params", False):
        return None
    if problem_spec.spatial_dims not in (1, 2):
        return None

    eval_split = split
    t_end = problem_spec.t_end_for_split(eval_split)

    batch_size = config.dataloader.batch_size
    def _plot(m):
        if not hasattr(m, "inference"):
            raise AttributeError(
                f"Final evaluation plots require model '{model}' to expose inference(u0, t)."
            )

        is_gukno = model == "gukno"
        dataloader = problem_spec.dataloaders_module.get_dataloaders(
            split=eval_split,
            batch_size=1 if is_gukno else batch_size,
            steps="all",
            seed=int(config.seed),
        )
        iterator = iter(dataloader)
        try:
            u0, u = jax.device_put(next(iterator))
        finally:
            if hasattr(iterator, "close"):
                iterator.close()

        if is_gukno:
            block_steps = _max_training_rollout_block_steps(config.loss_fn)
            sample_t = make_eval_time(u, t_end)
            raw_predictions = predict_gukno_rollout_paths(
                m,
                u0,
                sample_t,
                target_shape=u.shape,
                block_dt=block_steps * float(m.dt),
                path_names=("block-latent", "1-latent"),
            )
        else:
            sample_t = make_eval_time(u, t_end)
            raw_predictions = {
                model: predict_model(m, u0, sample_t, target_shape=u.shape)
            }
        inv_standardize_fn = problem_spec.make_inv_standardize_fn()
        initial_state = inv_standardize_fn(u0)
        target = inv_standardize_fn(u)
        predictions = {
            name: inv_standardize_fn(pred)
            for name, pred in raw_predictions.items()
        }
        figures = {
            "prediction": plot_predictions(
                problem_spec,
                sample_t,
                target,
                predictions,
                plot_type=(
                    "trajectory"
                    if problem_spec.spatial_dims == 1
                    else "final_prediction"
                ),
                channel=0,
                initial_state=initial_state if is_gukno else None,
                column_titles=(
                    _rollout_plot_titles(block_steps)
                    if is_gukno
                    else None
                ),
            ),
        }
        return figures

    return _plot


def make_validation_plot_fn(problem_spec, model: str, config):
    return _make_final_plot_fn(problem_spec, model, config, split="validation")


def get_loss_fn_for_model(model: str):
    try:
        module_name, function_name = LOSS_FUNCTIONS[model]
    except KeyError as exc:
        supported = ", ".join(sorted(LOSS_FUNCTIONS))
        raise ValueError(f"Unknown model '{model}'. Supported models: {supported}") from exc
    return getattr(import_module(module_name), function_name)


def run_training(argv=None):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    args, config = parse_train_args(argv)
    problem_spec = get_problem_spec(args.problem)
    prepare_config(config, args, problem_spec)
    configure_compilation_cache(config)

    from examples.utils.model_factories import get_model_factory
    from examples.utils.model_io import save_model_export

    factory = get_model_factory(args.model)
    from gukno.training import train_experiment

    def create_model_fn(arch_config):
        return factory(
            problem_spec,
            arch_config,
            rngs=nnx.Rngs(params=config.seed, dropout=config.seed + 1),
        )

    run_name = normalize_run_name(args.model, problem_spec.name, args.run_name)

    def save_trained_model(model, resolved_run_name):
        if not config.pickle:
            return
        save_path = PROJECT_ROOT / "models" / f"{resolved_run_name}.pkl"
        save_model_pickle(model, save_path)
        try:
            save_model_export(
                model,
                save_path.with_name(resolved_run_name),
                problem=problem_spec.name,
                model_name=args.model,
                config=config,
            )
        except Exception:
            # The pickle is already saved; still run the final evaluation.
            logger.exception("Could not write the portable model files.")
        append_run_summary(
            "model_saved",
            run_name=resolved_run_name,
            model_path=str(save_path),
        )

    model, resolved_run_name = train_experiment(
        config,
        checkpoint_dir=args.checkpoint_dir,
        run_name=run_name,
        create_model_fn=create_model_fn,
        create_dataloaders_fn=make_dataloaders_fn(problem_spec, args.model),
        create_gram_calibration_dataloader_fn=(
            make_gram_calibration_dataloader_fn(problem_spec)
            if bool(
                getattr(
                    getattr(config, "gram_calibration", None),
                    "enabled",
                    False,
                )
            )
            else None
        ),
        get_loss_fn=get_loss_fn_for_model(args.model),
        load_step=args.load_step,
        validation_eval_fn=make_validation_eval_fn(problem_spec, args.model, config),
        validation_plot_fn=make_validation_plot_fn(problem_spec, args.model, config),
        training_complete_fn=save_trained_model,
        #evaluate_model_fn=make_evaluate_model_fn(problem_spec, args.model, config),
    )

    return model, resolved_run_name
