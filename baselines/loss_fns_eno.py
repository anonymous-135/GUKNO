import jax
import jax.numpy as jnp
from gukno.utils.error_metrics import mse

def get_loss_fn(config):
    weights_config = getattr(config.loss_fn, "weights", {})

    def configured_weight(name, default=1.0):
        return float(getattr(weights_config, name, default))

    loss_weights = {
        "u_loss": configured_weight("u_loss"),
        "hamiltonian_pde_loss": configured_weight("hamiltonian_pde_loss", 1e-4),
    }

    chained = int(getattr(config.loss_fn, "rollout_steps", 0) or 0) > 0
    backprop_windows = int(getattr(config.loss_fn, "backprop_windows", -1))
    if backprop_windows != -1 and backprop_windows <= 0:
        raise ValueError(
            f"backprop_windows must be positive or -1, got {backprop_windows}."
        )

    def window_losses(model, u_0, u_points, t_points, x_points):
        u_points_pred, u_t_points_pred, G_H_du_points_pred = model.terms(
            u_0, t_points, x_points
        )
        return (
            mse(u_points, u_points_pred).mean(),
            mse(u_t_points_pred, G_H_du_points_pred).mean(),
        )

    def chained_losses(model, u_0, u_points, t_points, x_points):
        """Mean losses over consecutive windows (axis 1 of the points), each
        starting from the model's prediction at the end of the one before."""
        num_windows = t_points.shape[1]
        cut = jnp.zeros(num_windows, dtype=bool)
        if backprop_windows != -1:
            cut = cut.at[backprop_windows::backprop_windows].set(True)
        window_end = jnp.asarray([model.t_max], dtype=t_points.dtype)

        def window(u_start, inputs):
            should_cut, *points = inputs
            u_start = jax.lax.select(
                should_cut, jax.lax.stop_gradient(u_start), u_start
            )
            losses = window_losses(model, u_start, *points)
            return model(u_start, t=window_end)[:, 0], losses

        points = [jnp.moveaxis(a, 1, 0) for a in (u_points, t_points, x_points)]
        # Recompute each window in the backward pass: storing the physics term's
        # derivatives for 16 windows takes more than 32 GB.
        _, losses = jax.lax.scan(jax.checkpoint(window), u_0, (cut, *points))
        return tuple(loss.mean() for loss in losses)

    def loss_fn(model, batch, rng):
        u_0, u_points, t_points, x_points = batch
        if x_points.ndim == t_points.ndim:
            x_points = x_points[..., None]

        losses = chained_losses if chained else window_losses
        u_loss, hamiltonian_pde_loss = losses(
            model, u_0, u_points, t_points, x_points
        )

        loss_terms = {
            "u_loss": u_loss,
            "hamiltonian_pde_loss": hamiltonian_pde_loss,
        }

        total_loss = jnp.sum(
            jnp.stack([loss_weights[name] * loss_terms[name] for name in loss_terms])
        )

        metrics = loss_terms | {"total_loss": total_loss}

        return total_loss, (loss_terms, metrics)

    loss_fn.metrics = ["total_loss", "u_loss", "hamiltonian_pde_loss"]  # ty:ignore[unresolved-attribute]

    return loss_fn
