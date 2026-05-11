from typing import Callable
import logging

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import ml_collections
import numpy as np
import treescope
from flax import nnx
from rich.table import Table as RichTable

import wandb
from gukno.utils.error_metrics import aggregate
from gukno.utils.checkpointing import (
    init_checkpoint_manager,
    load_checkpoint,
    save_checkpoint,
)
from gukno.utils.logging_utils import get_console
from gukno.utils.optimizers import create_optimizer, get_lr_schedule
from gukno.utils.progress_bar import CustomProgress
from gukno.utils.train_eval_fns import get_train_eval


logger = logging.getLogger(__name__)

def train_experiment(
    config: ml_collections.ConfigDict,
    *,
    checkpoint_dir: str,
    run_name: str | None = None,
    create_model_fn: Callable,
    create_dataloaders_fn: Callable,
    get_loss_fn: Callable,
    load_step: int | None = None,
    evaluate_model_fn: Callable | None = None,
    validation_eval_fn: Callable | None = None,
    validation_plot_fn: Callable | None = None,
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

    train_dataset, val_dataset = create_dataloaders_fn(config)
    train_dataloader = iter(train_dataset)
    # Iterate through validation dataset once to get total_val_steps
    for total_val_steps, val_batch in enumerate(val_dataloader := iter(val_dataset), 1):
        pass
    val_dataloader.close()

    if grad_accum <= 0:
        raise ValueError("grad_accum_steps must be a positive integer.")

    loss_fn = get_loss_fn(config)
    metrics = nnx.MultiMetric(
        **{name: nnx.metrics.Average(name) for name in loss_fn.metrics}
    )

    checkpointing_config = config.checkpointing
    checkpoint_manager = None
    found_existing_checkpoint = False
    if checkpointing_config.enabled or checkpointing_config.load:
        checkpoint_manager, found_existing_checkpoint, run_name = (
            init_checkpoint_manager(absolute_path=checkpoint_dir, run_name=run_name)
        )
    logger.info("Run name: %s", run_name)
    logger.info("Training for num_steps: %s", num_steps)

    model = optimizer = None
    update_step = 0

    if (
        checkpointing_config.load
        and checkpoint_manager is not None
        and found_existing_checkpoint
    ):
        try:
            (
                model,
                optimizer,
                update_step,
                train_dataloader,
            ) = load_checkpoint(
                checkpoint_manager,
                lambda: create_model_fn(config.arch),
                lambda m: create_optimizer(config.optim, m, config.arch),
                step=load_step,
                dataloader_iter=train_dataloader,
            )
            logger.info("Loaded checkpoint from step %s", update_step)
        except Exception as exc:
            logger.warning("Failed to load checkpoint: %s", exc)
            update_step = 0

    if model is None:
        logger.info("Loading model and optimizer from scratch")
        model = create_model_fn(config.arch)
        optimizer = create_optimizer(config.optim, model, config.arch)
        update_step = 0

    assert model is not None
    assert optimizer is not None

    # Calculate total steps: add config steps to current step to extend training
    num_steps += update_step
    logger.info("Will train from step %s to step %s", update_step, num_steps)

    eval_model = nnx.merge(*nnx.split(model))
    eval_model.eval()

    pbar_config = config.progress_bar
    # pbar initialization moved to before training loop to avoid double init and incorrect args

    wandb_config = config.wandb
    if wandb_config.enabled:
        wandb.init(
            project=wandb_config.project,
            name=run_name,
            tags=wandb_config.tags,
            id=run_name,
            config=config,  # ty:ignore[invalid-argument-type]
        )

        if "lr_schedule" in config.optim and "learning_rate" in config.optim:
            fig = plt.figure()
            plt.title("Learning rate schedule")
            plt.plot(
                get_lr_schedule(
                    config.optim.lr_schedule,
                    warmup_steps=config.optim.warmup_steps,
                    learning_rate=config.optim.learning_rate,
                )(np.arange(num_steps))
            )
            plt.xlabel("Step")
            plt.ylabel("Learning rate")
            wandb.log({"learning_rate_schedule": wandb.Image(fig)}, step=update_step)
            plt.close(fig)

        wandb.log({"model": wandb.Html(treescope.render_to_html(model))}, step=update_step)
        wandb.run.summary["num_parameters"] = sum(
            (
                np.prod(x.shape) * (2 if jnp.iscomplexobj(x) else 1)
                for x in jax.tree.leaves(nnx.state(model, nnx.Param))
            ),
            0,
        )

    grad_norm = nnx.metrics.Average("grad_norm")

    train_step, eval_step = get_train_eval(loss_fn)

    cached_train_step = nnx.cached_partial(
        train_step,
        model,
        optimizer,
        metrics,
        grad_norm,
        nnx.Rngs(0),
    )

    cached_eval_step = nnx.cached_partial(
        eval_step, eval_model, metrics, nnx.Rngs(0)
    )

    # Determine logging frequency (in update steps)
    log_every_steps = getattr(training_config, "log_every_steps", 20)
    final_validation_enabled = validation_eval_fn is not None

    def log_final_dataset_eval(name, eval_fn, plot_fn):
        t, time_metrics = eval_fn(eval_model, aggregate_values=False)
        final_metrics = {
            k: float(aggregate(jnp.asarray(v), method="geometric_mean"))
            for k, v in time_metrics.items()
        }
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
        get_console().print(table)

        if wandb_config.enabled:
            final_log_step = update_step
            for key, value in final_metrics.items():
                wandb.run.summary[f"{name}/{key}"] = value

            wandb.log(
                {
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
                },
                step=final_log_step,
            )

            if plot_fn is not None:
                figures = plot_fn(eval_model)
                for key, fig in figures.items():
                    wandb.log(
                        {f"{name}/{key}_plot": wandb.Image(fig)},
                        step=final_log_step,
                    )
                    plt.close(fig)

    # Initialize step counters
    # micro_step: total batches processed
    # update_step: total optimizer updates
    micro_step = update_step * grad_accum

    # Adjust pbar to track update steps
    pbar = CustomProgress(
        pbar_config, num_steps, total_val_steps, current_step=update_step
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

    params = nnx.state(model, nnx.Param)
    total_params = sum(
        np.prod(x.shape) * (2 if jnp.iscomplexobj(x) else 1)
        for x in jax.tree.leaves(params)
    )
    logger.info("Total number of parameters: %s", total_params)

    try:
        for batch in train_dataloader:
            batch = jax.device_put(batch)
            cached_train_step(batch)
            micro_step += 1

            if micro_step % grad_accum != 0:
                continue

            update_step += 1
            pbar.update_train()

            if (
                getattr(training_config, "use_orthogonal_trivialization", False)
                and reanchor_orthogonal_every_steps
                and update_step % reanchor_orthogonal_every_steps == 0
            ):
                model.koopman.S.Q.reanchor()

            if update_step % log_every_steps == 0:
                train_metrics = {f"train/{k}": v for k, v in metrics.compute().items()}
                metrics.reset()

                grad_norm_val = grad_norm.compute()
                grad_norm.reset()

                for val_batch in (val_dataloader := iter(val_dataset)):
                    val_batch = jax.device_put(val_batch)
                    cached_eval_step(val_batch)
                    pbar.update_val()
                val_dataloader.close()

                val_metrics = {f"val/{k}": v for k, v in metrics.compute().items()}
                metrics.reset()

                if any(np.isnan(v) for v in val_metrics.values()):
                    logger.error(
                        "NaN detected in validation metrics at step %s. Terminating run.",
                        update_step,
                    )
                    if wandb_config.enabled:
                        wandb.finish(exit_code=1)
                    raise RuntimeError(f"NaN detected in validation metrics: {val_metrics}")

                combined_metrics = train_metrics | val_metrics
                if wandb_config.enabled:
                    wandb.log(combined_metrics, step=update_step)
                    wandb.log({"grad_norm": grad_norm_val}, step=update_step)

                if pbar_config.enabled:
                    pbar.reset_val()
                    pbar.update_table(
                        (
                            f"{train_metrics.get('train/total_loss', 'N/A')}",
                            f"{val_metrics.get('val/total_loss', 'N/A')}",
                        )
                    )

            if checkpointing_config.enabled and checkpoint_manager is not None:
                async_response = save_checkpoint(
                    checkpoint_manager,
                    model,
                    optimizer,
                    update_step,
                    dataloader_iter=train_dataloader,
                    metrics=jax.tree.map(lambda x: x.item(), combined_metrics),
                )

            if update_step >= num_steps:
                break
    finally:
        pbar.close()
        train_dataloader.close()

    if evaluate_model_fn and wandb_config.enabled:
        error_metrics = evaluate_model_fn(eval_model)
        wandb.log(
            {f"error_metrics/{k}": v for k, v in error_metrics.items()},
            step=update_step,
        )

    if final_validation_enabled:
        log_final_dataset_eval("validation", validation_eval_fn, validation_plot_fn)

    if wandb_config.enabled:
        wandb.finish()

    if checkpointing_config.enabled and checkpoint_manager is not None:
        async_response.result()

    return model, run_name
