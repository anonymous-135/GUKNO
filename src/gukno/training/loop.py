from pathlib import Path
from typing import Callable
import cloudpickle
import logging
import os

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import ml_collections
import numpy as np
import treescope
from flax import nnx
from rich.table import Table as RichTable

import wandb
from gukno.matrices.stiefel import (
    STIEFEL_PROJECTION_METHODS,
    count_direct_stiefel_matrices,
    project_stiefel_matrices,
)
from gukno.matrices.lu import DerivedCache
from gukno.training.early_stopping import EarlyStoppingTracker
from gukno.utils.error_metrics import aggregate
from gukno.utils.checkpointing import (
    init_checkpoint_manager,
    load_checkpoint,
    restore_empty_arrays,
    replace_checked,
    save_checkpoint,
)
from gukno.utils.run_config import check_resume_config, write_run_config
from gukno.utils.logging_utils import get_console
from gukno.utils.optimizers import (
    create_optimizer,
    get_lr_schedule,
    get_optimizer_eval_params,
)
from gukno.utils.progress_bar import CustomProgress
from gukno.utils.run_summary import RUN_SUMMARY_PATH_ENV, append_run_summary
from gukno.utils.train_eval_fns import (
    SampleWeightedAverage,
    get_train_eval,
    validate_loss_setup,
)


logger = logging.getLogger(__name__)


def _accept_periodic_validation(
    val_metrics, *, train_loss, grad_norm, step, previous_failed, terminal
):
    """Return False for one recoverable validation; never accept a broken score."""
    diagnostics = (grad_norm,) if train_loss is None else (grad_norm, train_loss)
    if not all(np.isfinite(v) for v in diagnostics):
        kind = "NaN" if any(np.isnan(v) for v in diagnostics) else "Infinity"
        raise RuntimeError(
            f"{kind} detected in training diagnostics at step {step}: "
            f"loss={train_loss}, grad_norm={grad_norm}"
        )
    invalid = [key for key, value in val_metrics.items() if not np.isfinite(value)]
    if not invalid:
        return True
    if terminal or previous_failed or train_loss is None:
        if terminal:
            reason = "terminal check"
        elif previous_failed:
            reason = "second consecutive failure"
        else:
            reason = "training loss unavailable"
        # The sweep runner recognizes the NaN diagnostic on a failed run.
        kind = "NaN" if any(np.isnan(val_metrics[k]) for k in invalid) else "Infinity"
        raise RuntimeError(
            f"{kind} detected in validation metrics at step {step} ({reason}): {invalid}"
        )
    logger.warning(
        "Skipping non-finite validation at step %s (%s); rechecking at the "
        "next scheduled validation. Training loss=%s, pre-clip grad_norm=%s.",
        step, invalid, train_loss, grad_norm,
    )
    return False


def initialize_model_parameters(model: nnx.Module, model_path: str | Path) -> None:
    """Warm-start ``model`` from a pickled model without optimizer state."""
    model_path = Path(model_path).expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Initial model does not exist: {model_path}")
    with model_path.open("rb") as model_file:
        source_model = cloudpickle.load(model_file)

    target_params = nnx.state(model, nnx.Param)
    source_params = nnx.to_pure_dict(nnx.state(source_model, nnx.Param))
    try:
        replace_checked(target_params, source_params, name="initial model")
    except Exception as exc:
        raise ValueError(
            f"Initial model parameters are incompatible with {type(model).__name__}: "
            f"{model_path}"
        ) from exc
    nnx.update(model, target_params)
    for _, graph_node in nnx.iter_graph(model):
        refresh_cache = getattr(graph_node, "refresh_cache", None)
        if callable(refresh_cache):
            refresh_cache()
    if hasattr(model, "train"):
        model.train()


def wandb_run_config(config: ml_collections.ConfigDict) -> dict:
    """Return an indexable W&B config with a flat channel-mixing key.

    Passing ``ConfigDict`` directly makes W&B treat its implementation fields
    as the config and serialize nested sections such as ``arch`` to YAML
    strings. Converting first preserves the actual nested dictionary schema.
    The explicit top-level key is convenient for panel grouping and legends.
    """
    run_config = config.to_dict()
    arch = run_config.get("arch", {})
    autoencoder_args = arch.get("autoencoder_args", {})
    channel_mixing = autoencoder_args.get("channel_mixing")
    if channel_mixing is not None:
        run_config["channel_mixing"] = channel_mixing
    return run_config


def _log_wandb_run_metadata(payload: dict) -> None:
    """Log non-timeseries run metadata at W&B's next available step.

    Curriculum stages resume the same W&B run from a checkpoint whose update
    step was already committed by the preceding stage. Reusing that optimizer
    step for startup artifacts makes W&B reject the log as out of order.
    """
    wandb.log(payload)


def sync_eval_model(
    model: nnx.Module,
    eval_model: nnx.Module,
    optimizer: nnx.Optimizer | None = None,
) -> None:
    """Refresh the eval clone, including Schedule-Free averaged parameters."""
    nnx.update(eval_model, nnx.state(model))
    if optimizer is not None:
        eval_params = nnx.state(eval_model, nnx.Param)
        nnx.replace_by_pure_dict(
            eval_params,
            get_optimizer_eval_params(optimizer, model),
        )
        nnx.update(eval_model, eval_params)
    eval_model.eval()


@nnx.jit(donate_argnames=("ema",))
def update_ema_model(ema: nnx.EMA, model: nnx.Module) -> None:
    """Update EMA once per applied optimizer update."""
    ema.update(model)


def _should_project_stiefel(
    update_step: int,
    num_steps: int,
    every_steps: int | None,
) -> bool:
    """Return whether this update is periodic or the terminal update."""
    return bool(
        every_steps is not None
        and update_step > 0
        and (update_step % every_steps == 0 or update_step >= num_steps)
    )


def _calibrate_lift_gains(model, train_dataset) -> None:
    """Set data-dependent feature gains of a ``feature_init`` lift, if present."""
    flow = getattr(getattr(model, "autoencoder", None), "flow", None)
    lift = getattr(flow, "lift_project", None)
    if not hasattr(lift, "calibrate_gains"):
        return
    u0, trajectory = next(iter(train_dataset))
    states = jnp.concatenate(
        [jnp.asarray(u0)[:, None], jnp.asarray(trajectory)], axis=1
    )
    states = states.reshape((-1,) + states.shape[2:])
    lift.calibrate_gains(states)
    logger.info("Calibrated the feature-lift gains on %d training states.", states.shape[0])


def _data_parallel_mesh(config: ml_collections.ConfigDict):
    """The device mesh for ``training.data_parallel_devices`` (None for one device)."""
    devices = int(getattr(config.training, "data_parallel_devices", 1))
    if devices < 1:
        raise ValueError("training.data_parallel_devices must be at least 1.")
    if devices == 1:
        return None
    available = jax.devices()
    if len(available) < devices:
        raise ValueError(
            f"training.data_parallel_devices={devices} but only {len(available)} "
            "devices are visible (set CUDA_VISIBLE_DEVICES)."
        )
    batch_size = int(config.dataloader.batch_size)
    if batch_size % devices:
        raise ValueError(
            f"dataloader.batch_size={batch_size} is not divisible by "
            f"training.data_parallel_devices={devices}."
        )
    logger.info(
        "Data parallel over %d devices: %d samples per device.",
        devices, batch_size // devices,
    )
    return jax.sharding.Mesh(np.array(available[:devices]), ("data",))


def _replicate(mesh, *objects) -> None:
    """Place the state of every NNX object on all devices of ``mesh``."""
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    for obj in objects:
        if obj is not None:
            nnx.update(obj, jax.device_put(nnx.state(obj), replicated))


def train_experiment(
    config: ml_collections.ConfigDict,
    *,
    checkpoint_dir: str,
    run_name: str | None = None,
    create_model_fn: Callable,
    create_dataloaders_fn: Callable,
    get_loss_fn: Callable,
    create_gram_calibration_dataloader_fn: Callable | None = None,
    load_step: int | None = None,
    evaluate_model_fn: Callable | None = None,
    validation_eval_fn: Callable | None = None,
    validation_plot_fn: Callable | None = None,
    training_complete_fn: Callable[[nnx.Module, str | None], None] | None = None,
):
    """
    Shared training loop used by all gukno example scripts.
    """

    num_steps = config.num_steps
    training_config = config.training
    count_params_only = getattr(training_config, "count_params", False)

    if count_params_only:
        model = create_model_fn(config.arch)
        params = nnx.state(model, nnx.Param)
        total_params = sum(
            np.prod(x.shape) * (2 if jnp.iscomplexobj(x) else 1)
            for x in jax.tree.leaves(params)
        )
        logger.info("Total number of parameters: %s", total_params)
        return model, run_name

    grad_accum = config.optim.grad_accum_steps
    mesh = _data_parallel_mesh(config)
    batch_sharding = (
        None
        if mesh is None
        else jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data"))
    )

    train_dataset, val_dataset = create_dataloaders_fn(config)
    train_dataloader = iter(train_dataset)
    # Do not decode the complete validation set merely to size a progress bar.
    # Grain IterDatasets generally do not expose cardinality; progress backends
    # accept ``None`` and render an indeterminate validation total instead.
    total_val_steps = getattr(val_dataset, "num_batches", None)

    gram_calibration_config = getattr(config, "gram_calibration", None)
    gram_calibration_enabled = bool(
        getattr(gram_calibration_config, "enabled", False)
    )
    gram_calibration_dataset = None
    if gram_calibration_enabled:
        if create_gram_calibration_dataloader_fn is None:
            raise ValueError(
                "gram_calibration.enabled requires a finite calibration "
                "dataloader factory."
            )
        if str(gram_calibration_config.strategy) != "isotropic_condition":
            raise ValueError(
                "Only gram_calibration.strategy='isotropic_condition' is "
                "currently supported."
            )
        calibration_weighting = str(
            getattr(gram_calibration_config, "weighting", "uniform")
        ).lower()
        if calibration_weighting not in {"uniform", "neural_stationary"}:
            raise ValueError(
                "gram_calibration.weighting must be 'uniform' or "
                "'neural_stationary'."
            )
        if not bool(getattr(config.arch, "gram_matrix", False)):
            raise ValueError("Corpus calibration requires arch.gram_matrix=true.")
        if bool(getattr(config.arch, "gram_trainable", True)):
            raise ValueError(
                "Corpus calibration requires arch.gram_trainable=false."
            )
        if bool(getattr(config.arch, "gram_determinant_normalize", False)) or bool(
            getattr(config.arch, "gram_spectral_normalize", False)
        ):
            raise ValueError(
                "Calibrated Gram factors must disable runtime determinant and "
                "spectral normalization."
            )
        if (
            str(getattr(config.loss_fn, "gram_regularizer", "none")) != "none"
            or float(getattr(config.loss_fn, "gram_regularizer_weight", 0.0))
            != 0.0
        ):
            raise ValueError(
                "Calibrated Gram factors must disable the Gram regularizer."
            )
        gram_calibration_dataset = (
            create_gram_calibration_dataloader_fn(config)
        )

    if grad_accum <= 0:
        raise ValueError("grad_accum_steps must be a positive integer.")

    loss_fn = get_loss_fn(config)
    loss_weights = (
        dict(config.loss_fn.weights)
        if getattr(loss_fn, "requires_weights", False)
        else None
    )
    use_ema_encoder = bool(
        getattr(loss_fn, "requires_ema_model", False)
        or getattr(config.loss_fn, "latent_ema_encoder", False)
    )
    ema_decay = float(
        getattr(
            config.loss_fn,
            "koopman_ema_decay",
            getattr(config.loss_fn, "latent_ema_decay", 0.999),
        )
    )
    if not 0.0 <= ema_decay < 1.0:
        raise ValueError("EMA decay must satisfy 0 <= decay < 1.")
    train_metric_names = getattr(loss_fn, "training_metrics", loss_fn.metrics)
    train_metric_state = nnx.MultiMetric(
        **{name: nnx.metrics.Average(name) for name in train_metric_names}
    )
    validation_metric_state = nnx.MultiMetric(
        **{name: SampleWeightedAverage(name) for name in loss_fn.metrics}
    )

    checkpointing_config = config.checkpointing
    checkpoint_manager = None
    found_existing_checkpoint = False
    if checkpointing_config.enabled or checkpointing_config.load:
        checkpoint_manager, found_existing_checkpoint, run_name = (
            init_checkpoint_manager(
                absolute_path=checkpoint_dir,
                run_name=run_name,
                save_interval_steps=int(
                    getattr(
                        checkpointing_config,
                        "save_interval_steps",
                        10_000,
                    )
                ),
            )
        )
    logger.info("Run name: %s", run_name)
    logger.info("Training for num_steps: %s", num_steps)

    model = optimizer = ema = None
    update_step = 0
    restored_from_checkpoint = False
    initialized_from_model = None
    restored_training_state: dict = {}
    train_rng = nnx.Rngs(config.seed)
    validation_seed = int(
        getattr(getattr(config, "dataloader", None), "validation_seed", -1)
    )
    if validation_seed < 0:
        validation_seed = int(config.seed)
    eval_rng = nnx.Rngs(validation_seed)

    if (
        checkpointing_config.load
        and checkpoint_manager is not None
        and found_existing_checkpoint
    ):
        try:
            check_resume_config(Path(checkpoint_dir) / run_name, config)
        except ValueError:
            checkpoint_manager.close()
            train_dataloader.close()
            raise
        try:
            (
                model,
                optimizer,
                *ema_result,
                update_step,
                train_dataloader,
            ) = load_checkpoint(
                checkpoint_manager,
                lambda: create_model_fn(config.arch),
                lambda m: create_optimizer(config.optim, m, config.arch),
                step=load_step,
                dataloader_iter=train_dataloader,
                create_ema=(
                    lambda restored_model: nnx.EMA(
                        restored_model,
                        decay=ema_decay,
                        only=nnx.Param,
                    )
                )
                if use_ema_encoder
                else None,
                train_rng=train_rng,
                training_state=restored_training_state,
            )
            if use_ema_encoder:
                ema = ema_result[0]
            restored_from_checkpoint = True
            logger.info("Loaded checkpoint from step %s", update_step)
        except Exception as exc:
            checkpoint_manager.close()
            train_dataloader.close()
            raise RuntimeError(
                "An existing checkpoint was found but could not be restored. "
                "Refusing to restart from scratch in the same checkpoint "
                "directory."
            ) from exc

    if checkpointing_config.enabled:
        write_run_config(Path(checkpoint_dir) / run_name, config)

    if model is None:
        logger.info("Loading model and optimizer from scratch")
        model = create_model_fn(config.arch)
        initial_model_path = str(
            getattr(training_config, "initial_model_path", "")
        ).strip()
        if initial_model_path:
            initialize_model_parameters(model, initial_model_path)
            initialized_from_model = str(
                Path(initial_model_path).expanduser().resolve()
            )
            logger.info(
                "Initialized model parameters from %s; optimizer state is new.",
                initialized_from_model,
            )
        else:
            _calibrate_lift_gains(model, train_dataset)
        optimizer = create_optimizer(config.optim, model, config.arch)
        update_step = 0
    if use_ema_encoder and ema is None:
        ema = nnx.EMA(model, decay=ema_decay, only=nnx.Param)

    assert model is not None
    assert optimizer is not None
    ema_model = None
    if use_ema_encoder:
        assert ema is not None
        # Build this view once. Its parameters share Variables with ``ema`` and
        # therefore reflect every subsequent ``ema.update(model)``. Clone the
        # graph first so teacher RNG/non-parameter state cannot alias the online
        # model inside the latent-target gradient calculation.
        ema_model = ema.apply_to(nnx.clone(model))
        ema_model.eval()

    gram_calibration_encoder_source = "online"
    if gram_calibration_enabled:
        gram_calibration_encoder_source = str(
            gram_calibration_config.encoder_source
        )
        if gram_calibration_encoder_source not in {"online", "ema"}:
            raise ValueError(
                "gram_calibration.encoder_source must be 'online' or 'ema'."
            )
        if gram_calibration_encoder_source == "ema" and ema_model is None:
            raise ValueError(
                "EMA Gram calibration requires an EMA encoder-enabled loss."
            )

    validate_loss_setup(
        loss_fn,
        weights=loss_weights,
        ema_model=ema_model,
    )

    # ``config.num_steps`` is the target update step, not an additional budget.
    # This makes retrying an interrupted command finish the original run rather
    # than silently extending it by another full training budget.
    logger.info("Will train from step %s to target step %s", update_step, num_steps)

    eval_model = nnx.merge(*nnx.split(model))
    eval_model.eval()
    pbar_config = config.progress_bar
    # pbar initialization moved to before training loop to avoid double init and incorrect args

    wandb_config = config.wandb
    if wandb_config.enabled:
        wandb_run_id = str(
            getattr(wandb_config, "run_id", "") or run_name
        ).strip()
        wandb_resume_mode = str(
            getattr(wandb_config, "resume_mode", "") or ""
        ).strip() or None
        wandb.init(
            project=wandb_config.project,
            name=run_name,
            group=getattr(wandb_config, "group", None),
            tags=wandb_config.tags,
            id=wandb_run_id,
            resume=wandb_resume_mode,
            config=wandb_run_config(config),
        )

        run_metadata = {}
        if "lr_schedule" in config.optim and "learning_rate" in config.optim:
            fig = plt.figure()
            plt.title("Learning rate schedule")
            plt.plot(
                get_lr_schedule(
                    config.optim.lr_schedule,
                    warmup_steps=config.optim.warmup_steps,
                    learning_rate=config.optim.learning_rate,
                    decay_steps=getattr(
                        config.optim, "cosine_decay_steps", 50_000
                    ),
                    alpha=getattr(config.optim, "cosine_alpha", 1e-3),
                    restart_steps=getattr(
                        config.optim, "cosine_restart_steps", ""
                    ),
                    restart_warmup_steps=getattr(
                        config.optim, "cosine_restart_warmup_steps", 0
                    ),
                    cycle_decay=getattr(config.optim, "cosine_cycle_decay", 1.0),
                    continuous=getattr(config.optim, "cosine_continuous", False),
                )(np.arange(num_steps))
            )
            plt.xlabel("Step")
            plt.ylabel("Learning rate")
            run_metadata["learning_rate_schedule"] = wandb.Image(fig)
            plt.close(fig)

        run_metadata["model"] = wandb.Html(treescope.render_to_html(model))
        _log_wandb_run_metadata(run_metadata)
        wandb.run.summary["num_parameters"] = sum(
            (
                np.prod(x.shape) * (2 if jnp.iscomplexobj(x) else 1)
                for x in jax.tree.leaves(nnx.state(model, nnx.Param))
            ),
            0,
        )

    def calibrate_gram(
        *,
        target_model: nnx.Module,
        source_model: nnx.Module,
        step: int,
        phase: str,
        mirror_model: nnx.Module | None = None,
    ):
        if not gram_calibration_enabled:
            return None
        assert gram_calibration_dataset is not None
        from gukno.training.gram_calibration import (
            estimate_observable_gram,
            install_observable_gram,
            parse_stationarity_lags,
        )

        logger.info(
            "Calibrating observable Gram at step %s from the %s encoder.",
            step,
            phase,
        )
        result = estimate_observable_gram(
            source_model,
            gram_calibration_dataset,
            condition_max=float(gram_calibration_config.condition_max),
            max_batches=int(gram_calibration_config.max_batches),
            encode_batch_size=int(
                gram_calibration_config.encode_batch_size
            ),
            weighting=str(
                getattr(gram_calibration_config, "weighting", "uniform")
            ),
            stationarity_lags=parse_stationarity_lags(
                str(
                    getattr(
                        gram_calibration_config,
                        "stationarity_lags",
                        "1,2,4,8",
                    )
                )
            ),
            measure_hidden_dim=int(
                getattr(gram_calibration_config, "measure_hidden_dim", 64)
            ),
            measure_num_steps=int(
                getattr(gram_calibration_config, "measure_num_steps", 200)
            ),
            measure_learning_rate=float(
                getattr(
                    gram_calibration_config,
                    "measure_learning_rate",
                    1e-3,
                )
            ),
            measure_batch_size=int(
                getattr(gram_calibration_config, "measure_batch_size", 4096)
            ),
            measure_entropy_weight=float(
                getattr(
                    gram_calibration_config,
                    "measure_entropy_weight",
                    1e-2,
                )
            ),
            measure_ess_min_fraction=float(
                getattr(
                    gram_calibration_config,
                    "measure_ess_min_fraction",
                    0.25,
                )
            ),
            measure_ess_weight=float(
                getattr(gram_calibration_config, "measure_ess_weight", 1.0)
            ),
            measure_logit_clip=float(
                getattr(gram_calibration_config, "measure_logit_clip", 5.0)
            ),
            measure_critic_features=int(
                getattr(
                    gram_calibration_config,
                    "measure_critic_features",
                    64,
                )
            ),
            measure_seed=int(
                getattr(
                    gram_calibration_config,
                    "measure_seed",
                    gram_calibration_config.seed,
                )
            ),
            pooling=str(getattr(gram_calibration_config, "pooling", "mean")),
            holdout_fraction=float(
                getattr(gram_calibration_config, "holdout_fraction", 0.0)
            ),
        )
        install_observable_gram(target_model, result.gram)
        if mirror_model is not None:
            install_observable_gram(mirror_model, result.gram)

        metrics = result.metrics()
        append_run_summary(
            "gram_calibration",
            run_name=run_name,
            step=step,
            phase=phase,
            encoder_source=(
                gram_calibration_encoder_source
                if phase == "periodic"
                else "selected_eval_model"
            ),
            source_split=str(gram_calibration_config.source_split),
            measure_interpretation=(
                "neural_positive_stationary_quadrature"
                if result.weighting == "neural_stationary"
                else "finite_training_occupation"
            ),
            measure_weighting=result.weighting,
            invariance_diagnostic=(
                "lagged_and_time_split_gram_drift_with_heldout_stationarity"
                if result.pooling == "pointwise"
                else "one_step_observable_gram_relative_drift"
            ),
            pooling=result.pooling,
            calibration_seed=int(gram_calibration_config.seed),
            condition_max=float(gram_calibration_config.condition_max),
            metrics=metrics,
        )
        logger.info(
            "Installed calibrated Gram: observations=%s, raw effective "
            "rank=%.3f/%s, condition=%.6g.",
            result.num_observations,
            result.effective_rank,
            result.gram.shape[0],
            result.condition_number,
        )
        if result.invariance:
            logger.info(
                "Invariance of the calibration measure: lag-Gram drift "
                "%.4g (uniform) -> %.4g (weighted); whitened lag drift "
                "%.4g -> %.4g; time-halves drift %.4g -> %.4g; held-out "
                "stationarity ratio %s; effective sample fraction %.3f.",
                result.invariance.get("lag_gram_drift_uniform_mean", float("nan")),
                result.invariance.get("lag_gram_drift_weighted_mean", float("nan")),
                result.invariance.get("lag_whitened_drift_uniform_mean", float("nan")),
                result.invariance.get("lag_whitened_drift_weighted_mean", float("nan")),
                result.invariance.get("time_halves_gram_drift_uniform", float("nan")),
                result.invariance.get("time_halves_gram_drift_weighted", float("nan")),
                (
                    f"{result.invariance['heldout_stationarity_ratio']:.3f}"
                    if "heldout_stationarity_ratio" in result.invariance
                    else "n/a"
                ),
                result.measure_effective_sample_fraction,
            )
        if wandb_config.enabled:
            wandb.log(
                {
                    f"gram_calibration/{key}": value
                    for key, value in metrics.items()
                },
                step=step,
            )
        return result

    stiefel_projection_every_steps = getattr(
        training_config,
        "stiefel_projection_every_steps",
        None,
    )
    if isinstance(stiefel_projection_every_steps, str):
        if stiefel_projection_every_steps.lower() in {"", "none", "null"}:
            stiefel_projection_every_steps = None
        else:
            stiefel_projection_every_steps = int(stiefel_projection_every_steps)
    if stiefel_projection_every_steps == 0:
        stiefel_projection_every_steps = None
    elif (
        stiefel_projection_every_steps is not None
        and stiefel_projection_every_steps < 0
    ):
        raise ValueError(
            "training.stiefel_projection_every_steps must be non-negative or None."
        )
    stiefel_projection_method = str(
        getattr(
            training_config,
            "stiefel_projection_method",
            "taylor_degree2",
        )
    )
    if stiefel_projection_method not in STIEFEL_PROJECTION_METHODS:
        raise ValueError(
            f"Unsupported Stiefel projection method {stiefel_projection_method!r}. "
            f"Expected one of: {sorted(STIEFEL_PROJECTION_METHODS)}."
        )
    stiefel_projection_iterations = int(
        getattr(training_config, "stiefel_projection_iterations", 1)
    )
    if stiefel_projection_iterations <= 0:
        raise ValueError("training.stiefel_projection_iterations must be positive.")

    stiefel_projection_enabled = stiefel_projection_every_steps is not None
    num_direct_stiefel_matrices = count_direct_stiefel_matrices(model)
    cached_stiefel_projection = (
        lambda: project_stiefel_matrices(
            model,
            stiefel_projection_method,
            stiefel_projection_iterations,
        )
        if stiefel_projection_enabled and num_direct_stiefel_matrices
        else None
    )
    cached_ema_stiefel_projection = (
        lambda: project_stiefel_matrices(
            ema_model,
            stiefel_projection_method,
            stiefel_projection_iterations,
        )
        if stiefel_projection_enabled
        and num_direct_stiefel_matrices
        and ema_model is not None
        else None
    )

    grad_norm = nnx.metrics.Average("grad_norm")
    update_ema_inside_train_step = bool(
        use_ema_encoder
        and grad_accum == 1
        and cached_stiefel_projection is None
    )
    if mesh is not None:
        _replicate(
            mesh, model, optimizer, ema, ema_model, eval_model,
            train_metric_state, validation_metric_state, grad_norm,
            train_rng, eval_rng,
        )
    train_step, eval_step = get_train_eval(
        loss_fn,
        use_ema_encoder=use_ema_encoder,
        update_ema_every_step=update_ema_inside_train_step,
        mesh=mesh,
    )

    cached_train_step = nnx.cached_partial(
        train_step,
        model,
        optimizer,
        train_metric_state,
        grad_norm,
        train_rng,
        ema,
        ema_model,
    )

    cached_ema_update = (
        nnx.cached_partial(update_ema_model, ema, model)
        if use_ema_encoder and not update_ema_inside_train_step
        else None
    )

    cached_eval_step = nnx.cached_partial(
        eval_step,
        eval_model,
        validation_metric_state,
        eval_rng,
        ema_model,
    )

    # Determine logging frequency (in update steps)
    log_every_steps = getattr(training_config, "log_every_steps", 20)
    select_best_model = bool(
        getattr(training_config, "select_best_model", True)
    )
    if (
        gram_calibration_enabled
        and bool(gram_calibration_config.final_calibration)
        and select_best_model
    ):
        raise ValueError(
            "gram_calibration.final_calibration cannot be combined with "
            "best-model selection because it would mutate the model after "
            "its selection metric was measured. Use periodic calibration "
            "or disable training.select_best_model."
        )
    best_model_metric_name = str(
        getattr(training_config, "best_model_metric", "val/total_loss")
    )
    # A best model stored under another scope (e.g. an earlier curriculum stage
    # whose validation used a shorter horizon under the same metric name) is
    # not comparable. Empty by default.
    best_model_scope = str(getattr(training_config, "best_model_scope", "") or "")
    early_stopping_enabled = bool(
        getattr(training_config, "early_stopping_enabled", False)
    )
    early_stopping_metric_name = str(
        getattr(training_config, "early_stopping_metric", "")
    ).strip() or best_model_metric_name
    if early_stopping_enabled and not select_best_model:
        raise ValueError("Early stopping requires training.select_best_model=true.")
    if (
        early_stopping_enabled
        and early_stopping_metric_name != best_model_metric_name
    ):
        raise ValueError(
            "Early stopping and best-model selection must use the same metric."
        )
    early_stopping_state = restored_training_state.get("early_stopping")
    early_stopping = (
        EarlyStoppingTracker.from_state_dict(early_stopping_state)
        if early_stopping_enabled and early_stopping_state
        else EarlyStoppingTracker(
            start_step=int(
                getattr(training_config, "early_stopping_start_step", 0)
            ),
            patience_steps=int(
                getattr(training_config, "early_stopping_patience_steps", 10_000)
            ),
            min_relative_delta=float(
                getattr(
                    training_config,
                    "early_stopping_min_relative_delta",
                    1e-3,
                )
            ),
        )
        if early_stopping_enabled
        else None
    )
    if early_stopping is not None:
        if early_stopping.patience_steps <= 0:
            raise ValueError("Early-stopping patience must be positive.")
        if not 0.0 <= early_stopping.min_relative_delta < 1.0:
            raise ValueError(
                "Early-stopping relative improvement must be in [0, 1)."
            )
    best_model_metric_value = (
        early_stopping.best_value if early_stopping is not None else None
    )
    best_model_step = (
        early_stopping.best_step if early_stopping is not None else None
    )
    best_eval_model = None
    restored_best_model_state = restored_training_state.get("best_model")
    best_record = restored_training_state.get("best_model_record")
    # A best model chosen by another metric (an earlier curriculum stage) is not
    # comparable. Early stopping additionally needs its own saved history.
    restore_best_model = bool(
        select_best_model
        and restored_best_model_state is not None
        and (
            best_record is None
            or (
                str(best_record["metric"]) == best_model_metric_name
                and str(best_record.get("scope", "")) == best_model_scope
            )
        )
        and (early_stopping_state if early_stopping_enabled else best_record)
    )
    if restore_best_model:
        best_eval_model = nnx.clone(eval_model, arrays=True)
        best_state = nnx.state(best_eval_model, nnx.Not(DerivedCache))
        replace_checked(
            best_state,
            restore_empty_arrays(restored_best_model_state, nnx.to_pure_dict(best_state)),
            name="best model",
        )
        nnx.update(best_eval_model, best_state)
        for _, graph_node in nnx.iter_graph(best_eval_model):
            refresh_cache = getattr(graph_node, "refresh_cache", None)
            if callable(refresh_cache):
                refresh_cache()
        if early_stopping is None:
            best_model_metric_value = float(best_record["value"])
            best_model_step = int(best_record["step"])
    last_validation_step = None
    validation_failed = False

    def consider_best_model(val_metrics, step):
        nonlocal best_model_metric_value, best_model_step, best_eval_model

        if not select_best_model:
            return False
        if best_model_metric_name not in val_metrics:
            raise KeyError(
                f"Best-model metric '{best_model_metric_name}' was not "
                f"reported by validation. Available metrics: "
                f"{sorted(val_metrics)}"
            )
        metric_value = float(np.asarray(val_metrics[best_model_metric_name]))
        if early_stopping is not None:
            is_exact_best, should_stop = early_stopping.observe(
                metric_value,
                step,
            )
        else:
            is_exact_best = bool(
                np.isfinite(metric_value)
                and (
                    best_model_metric_value is None
                    or metric_value < best_model_metric_value
                )
            )
            should_stop = False
        if is_exact_best:
            best_model_metric_value = metric_value
            best_model_step = step
            # Copy the arrays: training donates the live buffers, which
            # ``eval_model`` may share.
            best_eval_model = nnx.clone(eval_model, arrays=True)
            logger.info(
                "New best model at step %s: %s=%.12g",
                step,
                best_model_metric_name,
                metric_value,
            )
        return should_stop

    def checkpoint_training_state():
        state = {}
        if early_stopping is not None:
            state["early_stopping"] = early_stopping.state_dict()
        if best_eval_model is not None:
            state["best_model"] = nnx.to_pure_dict(
                nnx.state(best_eval_model, nnx.Not(DerivedCache))
            )
            state["best_model_record"] = {
                "metric": best_model_metric_name,
                "value": best_model_metric_value,
                "step": best_model_step,
                **({"scope": best_model_scope} if best_model_scope else {}),
            }
        return state or None

    def evaluate_validation(step: int, *, update_progress: bool = False):
        validation_metric_state.reset()
        val_dataloader = iter(val_dataset)
        try:
            for val_batch in val_dataloader:
                val_batch = jax.device_put(val_batch)
                cached_eval_step(
                    batch=val_batch,
                    weights=loss_weights,
                    update_step=jnp.asarray(step, dtype=jnp.int32),
                )
                if update_progress:
                    pbar.update_val()
        finally:
            val_dataloader.close()
        metrics = {
            f"val/{key}": value
            for key, value in validation_metric_state.compute().items()
        }
        validation_metric_state.reset()
        return metrics
    final_validation_enabled = validation_eval_fn is not None

    def log_final_dataset_eval(name, eval_fn, plot_fn):
        eval_output = eval_fn(eval_model, aggregate_values=False)
        if len(eval_output) == 3:
            t, time_metrics, eval_metadata = eval_output
        else:
            t, time_metrics = eval_output
            eval_metadata = {}
        final_metrics = {
            k: float(aggregate(jnp.asarray(v), method="geometric_mean"))
            for k, v in time_metrics.items()
        }
        summary_values = {}
        if name == "validation" and {"H", "M", "N", "l2"} <= final_metrics.keys():
            invariant_geomean = float(
                (final_metrics["H"] * final_metrics["M"] * final_metrics["N"]) ** (1.0 / 3.0)
            )
            objective = invariant_geomean + 0.01 * final_metrics["l2"]
            peak_vram_mb = max(
                (
                    float(stats.get("peak_bytes_in_use", 0.0)) / 1024**2
                    for device in jax.devices()
                    if (stats := device.memory_stats())
                ),
                default=float("nan"),
            )
            print(f"objective: {objective:.12g}")
            print(f"validation/H: {final_metrics['H']:.12g}")
            print(f"validation/M: {final_metrics['M']:.12g}")
            print(f"validation/N: {final_metrics['N']:.12g}")
            print(f"validation/l2: {final_metrics['l2']:.12g}")
            print(f"validation/invariant_geomean: {invariant_geomean:.12g}")
            print(f"peak_vram_mb: {peak_vram_mb:.12g}")
            summary_values = {
                "objective": objective,
                "invariant_geomean": invariant_geomean,
                "peak_vram_mb": peak_vram_mb,
            }
        if os.environ.get(RUN_SUMMARY_PATH_ENV):
            summary_values["last_time_metrics"] = {
                key: float(np.asarray(values)[-1]) for key, values in time_metrics.items()
            }
        append_run_summary(
            "final_evaluation",
            run_name=run_name,
            dataset=name,
            step=update_step,
            metrics=final_metrics,
            metadata=eval_metadata,
            **summary_values,
        )
        table = RichTable(
            title=f"Final {name.replace('_', ' ').title()}",
            header_style="bold cyan",
            border_style="cyan",
            title_style="bold cyan",
        )
        table.add_column("Metric", style="bold", no_wrap=True)
        table.add_column("Value", justify="right", style="green")
        for key, value in sorted(final_metrics.items()):
            table.add_row(key, f"{value:.6g}")
        for key, value in sorted(eval_metadata.items()):
            table.add_row(key, str(value))
        get_console().print(table)

        if wandb_config.enabled:
            for key, value in final_metrics.items():
                wandb.run.summary[f"{name}/{key}"] = value
            for key, value in eval_metadata.items():
                wandb.run.summary[f"{name}/{key}"] = value

            wandb_payload = {
                f"{name}/errors": wandb.plot.line_series(
                    xs=[float(time_value) for time_value in t],
                    ys=[
                        [float(metric_value) for metric_value in np.asarray(values)]
                        for values in time_metrics.values()
                    ],
                    keys=list(time_metrics.keys()),
                    title=f"{name}/errors",
                    xname="t",
                )
            }
            wandb_payload.update(
                {
                    f"{name}/{key}": value
                    for key, value in eval_metadata.items()
                }
            )
            if plot_fn is not None:
                plot_output = plot_fn(eval_model)
                if isinstance(plot_output, tuple):
                    figures, plot_metrics = plot_output
                else:
                    figures = plot_output
                    plot_metrics = {}
                for key, value in plot_metrics.items():
                    metric_key = f"{name}/{key}"
                    wandb.run.summary[metric_key] = value
                if plot_metrics:
                    wandb_payload.update(
                        {
                            f"{name}/{key}": value
                            for key, value in plot_metrics.items()
                        }
                    )
                for key, fig in figures.items():
                    wandb_payload[f"{name}/{key}_plot"] = wandb.Image(fig)
                    plt.close(fig)
            # Final artifacts are not optimizer-step time series. Let W&B use
            # its next internal step so a stage boundary cannot write backward.
            wandb.log(wandb_payload)

    # Initialize step counters
    # micro_step: total batches processed
    # update_step: total optimizer updates
    micro_step = update_step * grad_accum

    # Adjust pbar to track update steps
    pbar = CustomProgress(
        pbar_config,
        max(num_steps, update_step),
        total_val_steps,
        current_step=update_step,
    )

    logger.info(
        "Starting training loop. Max update steps: %s. Log every: %s steps.",
        num_steps,
        log_every_steps,
    )
    reanchor_orthogonal_every_steps = getattr(
        training_config, "reanchor_orthogonal_every_steps", None
    )
    combined_metrics = {}
    async_response = None
    last_checkpoint_step = update_step if restored_from_checkpoint else None
    last_stiefel_projection_step = None
    last_gram_calibration_step = None
    training_loop_completed = False
    restored_patience_exhausted = bool(
        early_stopping is not None
        and early_stopping_state
        and early_stopping.last_qualifying_step is not None
        and update_step - early_stopping.last_qualifying_step
        >= early_stopping.patience_steps
    )
    early_stopped = restored_patience_exhausted
    early_stop_requested = restored_patience_exhausted
    if restored_patience_exhausted:
        # The validating checkpoint was durable but the queue may have been
        # interrupted before it wrote its stage-complete marker.
        last_validation_step = update_step

    params = nnx.state(model, nnx.Param)
    total_params = sum(
        np.prod(x.shape) * (2 if jnp.iscomplexobj(x) else 1)
        for x in jax.tree.leaves(params)
    )
    logger.info("Total number of parameters: %s", total_params)
    append_run_summary(
        "training_metadata",
        run_name=run_name,
        start_step=update_step,
        target_step=num_steps,
        restored_from_checkpoint=restored_from_checkpoint,
        initialized_from_model=initialized_from_model,
        num_parameters=int(total_params),
        gradient_accumulation_steps=grad_accum,
        ema_encoder=use_ema_encoder,
        ema_decay=ema_decay if use_ema_encoder else None,
        checkpointing_enabled=bool(checkpointing_config.enabled),
        checkpoint_root=str(checkpoint_dir),
        stiefel_projection_enabled=stiefel_projection_enabled,
        stiefel_projection_every_steps=stiefel_projection_every_steps,
        stiefel_projection_method=(
            stiefel_projection_method if stiefel_projection_enabled else None
        ),
        stiefel_projection_iterations=(
            stiefel_projection_iterations if stiefel_projection_enabled else None
        ),
        ema_stiefel_projection_every_steps=(
            stiefel_projection_every_steps
            if cached_ema_stiefel_projection is not None
            else None
        ),
        num_direct_stiefel_matrices=num_direct_stiefel_matrices,
        gram_calibration_enabled=gram_calibration_enabled,
        gram_calibration_strategy=(
            str(gram_calibration_config.strategy)
            if gram_calibration_enabled
            else None
        ),
        gram_calibration_encoder_source=(
            gram_calibration_encoder_source
            if gram_calibration_enabled
            else None
        ),
        gram_calibration_seed=(
            int(gram_calibration_config.seed)
            if gram_calibration_enabled
            else None
        ),
        gram_calibration_max_batches=(
            int(gram_calibration_config.max_batches)
            if gram_calibration_enabled
            else None
        ),
        early_stopping_enabled=early_stopping_enabled,
        early_stopping_metric=(
            early_stopping_metric_name if early_stopping_enabled else None
        ),
    )

    should_validate_at_start = bool(
        early_stopping is not None
        and getattr(training_config, "validate_at_start", False)
        and update_step == early_stopping.start_step
        and not early_stopping_state
    )
    if should_validate_at_start:
        logger.info(
            "Establishing early-stopping baseline at step %s.", update_step
        )
        sync_eval_model(model, eval_model, optimizer)
        baseline_metrics = evaluate_validation(update_step, update_progress=True)
        last_validation_step = update_step
        if not all(np.isfinite(v) for v in baseline_metrics.values()):
            raise RuntimeError(
                "NaN detected in early-stopping baseline metrics: "
                f"{baseline_metrics}"
            )
        combined_metrics = baseline_metrics
        consider_best_model(baseline_metrics, update_step)
        append_run_summary(
            "early_stopping_baseline",
            run_name=run_name,
            step=update_step,
            metric=early_stopping_metric_name,
            value=float(np.asarray(baseline_metrics[early_stopping_metric_name])),
        )
        if wandb_config.enabled:
            wandb.run.summary["early_stopping/baseline_step"] = update_step
            wandb.run.summary["early_stopping/baseline_value"] = float(
                np.asarray(baseline_metrics[early_stopping_metric_name])
            )
        if pbar_config.enabled:
            pbar.reset_val()

    try:
        for batch in (
            train_dataloader
            if update_step < num_steps and not early_stop_requested
            else ()
        ):
            batch = jax.device_put(batch, batch_sharding)
            cached_train_step(
                batch=batch,
                weights=loss_weights,
                update_step=jnp.asarray(update_step, dtype=jnp.int32),
            )
            micro_step += 1

            if micro_step % grad_accum != 0:
                continue

            update_step += 1
            should_project_stiefel = bool(
                cached_stiefel_projection is not None
                and _should_project_stiefel(
                    update_step,
                    num_steps,
                    stiefel_projection_every_steps,
                )
            )
            if should_project_stiefel:
                cached_stiefel_projection()
                last_stiefel_projection_step = update_step

            if cached_ema_update is not None:
                cached_ema_update()
                # Keep the EMA close to its ordinary Euclidean averaging
                # trajectory by applying the same periodic cleanup cadence as
                # the online model. Project after averaging so both end this
                # update on the manifold.
                if (
                    should_project_stiefel
                    and cached_ema_stiefel_projection is not None
                ):
                    cached_ema_stiefel_projection()

            if gram_calibration_enabled:
                from gukno.training.gram_calibration import (
                    should_calibrate_gram,
                )

                if should_calibrate_gram(
                    update_step,
                    warmup_steps=int(
                        gram_calibration_config.warmup_steps
                    ),
                    every_steps=int(
                        gram_calibration_config.every_steps
                    ),
                ):
                    calibration_source = (
                        ema_model
                        if gram_calibration_encoder_source == "ema"
                        else model
                    )
                    assert calibration_source is not None
                    calibrate_gram(
                        target_model=model,
                        source_model=calibration_source,
                        mirror_model=ema_model,
                        step=update_step,
                        phase="periodic",
                    )
                    last_gram_calibration_step = update_step

            pbar.update_train()

            if (
                getattr(training_config, "use_orthogonal_trivialization", False)
                and reanchor_orthogonal_every_steps
                and update_step % reanchor_orthogonal_every_steps == 0
            ):
                model.koopman.S.Q.reanchor()

            if update_step % log_every_steps == 0:
                train_metrics = {
                    f"train/{k}": v
                    for k, v in train_metric_state.compute().items()
                }
                train_metric_state.reset()

                grad_norm_val = grad_norm.compute()
                grad_norm.reset()

                sync_eval_model(model, eval_model, optimizer)
                val_metrics = evaluate_validation(
                    update_step,
                    update_progress=True,
                )
                last_validation_step = update_step

                combined_metrics = train_metrics | val_metrics
                # Log even the check that terminates the run. Previously its
                # training diagnostics were lost on the validation exception.
                if wandb_config.enabled:
                    wandb.log(
                        combined_metrics | {"grad_norm": grad_norm_val},
                        step=update_step,
                    )
                try:
                    validation_failed = not _accept_periodic_validation(
                        val_metrics,
                        train_loss=train_metrics.get("train/total_loss"),
                        grad_norm=grad_norm_val,
                        step=update_step,
                        previous_failed=validation_failed,
                        terminal=update_step >= num_steps,
                    )
                except RuntimeError:
                    if wandb_config.enabled:
                        wandb.finish(exit_code=1)
                    raise
                if not validation_failed:
                    early_stop_requested = consider_best_model(val_metrics, update_step)

                if pbar_config.enabled:
                    pbar.reset_val()
                    pbar.update_table(
                        (
                            f"{train_metrics.get('train/total_loss', 'N/A')}",
                            f"{val_metrics.get('val/total_loss', 'N/A')}",
                        )
                    )

            if (
                checkpointing_config.enabled
                and checkpoint_manager is not None
                and not validation_failed
                and checkpoint_manager.should_save(update_step)
            ):
                async_response = save_checkpoint(
                    checkpoint_manager,
                    model,
                    optimizer,
                    update_step,
                    dataloader_iter=train_dataloader,
                    metrics=jax.tree.map(lambda x: x.item(), combined_metrics),
                    ema=ema,
                    train_rng=train_rng,
                    training_state=checkpoint_training_state(),
                )
                last_checkpoint_step = update_step

            if early_stop_requested:
                early_stopped = True
                logger.info(
                    "Early stopping at step %s after %s steps without a "
                    "qualifying relative improvement.",
                    update_step,
                    early_stopping.patience_steps,
                )
                break

            if update_step >= num_steps:
                break

        # A run restored at its terminal step skips the loop above. Project
        # that state before final validation and artifact serialization too.
        if (
            cached_stiefel_projection is not None
            and update_step > 0
            and update_step >= num_steps
            and last_stiefel_projection_step != update_step
        ):
            cached_stiefel_projection()
            if cached_ema_stiefel_projection is not None:
                cached_ema_stiefel_projection()
            last_stiefel_projection_step = update_step
        training_loop_completed = True
    finally:
        try:
            if checkpoint_manager is not None:
                # Always preserve the exact final optimizer update, even when
                # num_steps is not a multiple of the periodic save interval.
                # Keep the live Grain iterator open until the asynchronous
                # commit is durable so its saved cursor cannot be invalidated.
                if (
                    checkpointing_config.enabled
                    and training_loop_completed
                    and not validation_failed
                    and update_step > 0
                    and last_checkpoint_step != update_step
                ):
                    async_response = save_checkpoint(
                        checkpoint_manager,
                        model,
                        optimizer,
                        update_step,
                        dataloader_iter=train_dataloader,
                        metrics=jax.tree.map(
                            lambda x: x.item(), combined_metrics
                        ),
                        ema=ema,
                        train_rng=train_rng,
                        training_state=checkpoint_training_state(),
                        force=True,
                    )
                    last_checkpoint_step = update_step
                if async_response is not None:
                    async_response.result()
                checkpoint_manager.close()
        finally:
            pbar.close()
            train_dataloader.close()

    logger.info(
        "Training complete at step %s; starting final evaluation.", update_step
    )
    sync_eval_model(model, eval_model, optimizer)
    if select_best_model and last_validation_step != update_step:
        # The periodic validation schedule can skip the terminal optimizer
        # update (for example, step 7,500 with a 1,000-step interval). Check
        # that exact final state before choosing the artifact to serialize.
        final_val_metrics = evaluate_validation(update_step)
        if not all(np.isfinite(v) for v in final_val_metrics.values()):
            raise RuntimeError(
                f"NaN detected in final validation metrics: {final_val_metrics}"
            )
        consider_best_model(final_val_metrics, update_step)

    append_run_summary(
        "training_finished",
        run_name=run_name,
        step=update_step,
        checkpoint_step=last_checkpoint_step,
        best_model_metric=best_model_metric_name if select_best_model else None,
        best_model_metric_value=best_model_metric_value,
        best_model_step=best_model_step,
        early_stopped=early_stopped,
        early_stopping_reference_value=(
            early_stopping.reference_value
            if early_stopping is not None
            else None
        ),
        early_stopping_last_qualifying_step=(
            early_stopping.last_qualifying_step
            if early_stopping is not None
            else None
        ),
        last_gram_calibration_step=last_gram_calibration_step,
        metrics={
            key: float(np.asarray(value))
            for key, value in combined_metrics.items()
        },
    )
    if select_best_model and best_eval_model is not None:
        eval_model = best_eval_model
        logger.info(
            "Using best model from step %s for final artifact and evaluation.",
            best_model_step,
        )
        if wandb_config.enabled:
            wandb.run.summary["best_model/metric"] = best_model_metric_name
            wandb.run.summary["best_model/metric_value"] = best_model_metric_value
            wandb.run.summary["best_model/step"] = best_model_step
            wandb.run.summary["early_stopping/stopped"] = early_stopped
    if gram_calibration_enabled and bool(
        gram_calibration_config.final_calibration
    ):
        # The serialized artifact may be a best-validation clone rather than
        # the online/EMA iterate. Re-estimate with that exact selected encoder
        # so its fixed G still represents its own learned dictionary.
        calibrate_gram(
            target_model=eval_model,
            source_model=eval_model,
            step=update_step,
            phase="final",
        )
    if training_complete_fn is not None:
        # Checkpoints retain the online Schedule-Free iterate plus optimizer
        # state so training can resume exactly. The final model artifact is the
        # best validation evaluation iterate (or the final iterate if no
        # validation pass was available).
        training_complete_fn(eval_model, run_name)
    if evaluate_model_fn and wandb_config.enabled:
        error_metrics = evaluate_model_fn(eval_model)
        wandb.log(
            {f"error_metrics/{k}": v for k, v in error_metrics.items()}
        )

    if final_validation_enabled:
        logger.info("Starting final validation metrics and plots.")
        log_final_dataset_eval("validation", validation_eval_fn, validation_plot_fn)

    if wandb_config.enabled:
        logger.info("Final evaluation complete; finishing W&B run.")
        wandb.finish()

    return model, run_name
