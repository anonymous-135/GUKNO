import jax.numpy as jnp

from gukno.utils.error_metrics import mse


def get_loss_fn(config):
    """KNO's loss (KoopmanLab ``koopman.train``): 5 x prediction MSE + 0.5 x reconstruction MSE.

    The prediction term is the mean over the rollout, the reconstruction term
    the sum over the rollout of the error of reconstructing each step's input
    (the initial state, then the model's own predictions), as in the authors'
    code. ``loss_fn.reconstruction_reduction = "mean"`` averages it over the
    rollout instead, so its weight does not grow with the horizon. ``prediction_loss`` is the FNO stepper's ``u_loss`` (unweighted), to
    select the best model on.
    """
    weights = getattr(config.loss_fn, "weights", {})
    w_pred = float(getattr(weights, "u_loss", 5.0))
    w_recon = float(getattr(weights, "reconstruction_loss", 0.5))
    num_steps = config.dataloader.num_steps
    backprop_steps = config.loss_fn.backprop_steps
    reduction = getattr(config.loss_fn, "reconstruction_reduction", "sum")
    if reduction not in ("sum", "mean"):
        raise ValueError(f"reconstruction_reduction must be 'sum' or 'mean', got {reduction!r}")

    def loss_fn(model, batch, rng):
        u_0, u_traj = batch
        u_pred, u_recon = model.rollout(u_0, num_steps, backprop_steps)
        inputs = jnp.concatenate([u_0[:, None], u_pred[:, :-1]], axis=1)
        spatial_axes = tuple(range(-2, -model.spatial_dims - 2, -1))
        u_loss = mse(u_pred, u_traj, axis=spatial_axes).mean()
        # mean over batch and channels per step, then summed (authors) or averaged over steps
        per_step = mse(u_recon, inputs, axis=spatial_axes).mean(
            axis=tuple(i for i in range(u_recon.ndim - model.spatial_dims) if i != 1))
        reconstruction_loss = per_step.sum() if reduction == "sum" else per_step.mean()
        loss_terms = {"u_loss": u_loss, "reconstruction_loss": reconstruction_loss}
        total_loss = w_pred * u_loss + w_recon * reconstruction_loss
        metrics = {"total_loss": total_loss} | loss_terms | {"prediction_loss": u_loss}
        return total_loss, (loss_terms, metrics)

    loss_fn.training_metrics = ["total_loss", "u_loss", "reconstruction_loss"]
    loss_fn.metrics = loss_fn.training_metrics + ["prediction_loss"]
    return loss_fn
