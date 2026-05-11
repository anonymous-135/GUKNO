from flax import nnx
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

    def loss_fn(model, batch, rng=nnx.Rngs(0)):
        u_0, u_points, t_points, x_points = batch
        if x_points.ndim == t_points.ndim:
            x_points = x_points[..., None]

        u_points_pred = model.u(u_0, t_points, x_points)
        u_t_points_pred = model.u_t(u_0, t_points, x_points)
        G_H_du_points_pred = model.G_H_du(u_0, t_points, x_points)

        u_loss = mse(u_points, u_points_pred).mean()
        hamiltonian_pde_loss = mse(u_t_points_pred, G_H_du_points_pred).mean()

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
