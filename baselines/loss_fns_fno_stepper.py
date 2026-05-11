import jax.numpy as jnp
from flax import nnx
from gukno.utils.error_metrics import nmse, mse

def get_loss_fn(config):

    error_metrics = {
        "nmse": nmse,
        "mse": mse,
    }

    weights_config = getattr(config.loss_fn, "weights", {})

    def configured_weight(name, default=1.0):
        return float(getattr(weights_config, name, default))

    num_steps = config.dataloader.num_steps
    error_metric = error_metrics[config.loss_fn.error_metric]
    backprop_steps = config.loss_fn.backprop_steps

    loss_weights = {"u_loss": configured_weight("u_loss")}

    def loss_fn(model, batch, rng=nnx.Rngs(0)):
        u_0, u_traj = batch

        u_pred = model(u_0, steps=num_steps, backprop_steps=backprop_steps)

        spatial_axes = tuple(range(-2, -model.spatial_dims-2, -1))
        loss_terms = {"u_loss" : error_metric(u_pred, u_traj, axis = spatial_axes).mean()}

        total_loss = jnp.sum(
            jnp.stack([loss_weights[name] * loss_terms[name] for name in loss_terms])
        )

        metrics = {"total_loss": total_loss} | loss_terms

        return total_loss, (loss_terms, metrics)

    loss_fn.metrics = ["total_loss", "u_loss"]

    return loss_fn
