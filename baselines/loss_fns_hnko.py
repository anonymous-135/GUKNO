import jax.numpy as jnp
from gukno.utils.error_metrics import mse

def get_loss_fn(config):
    weights_config = getattr(config.loss_fn, "weights", {})

    def configured_weight(name, default=1.0):
        return float(getattr(weights_config, name, default))

    num_steps = config.dataloader.num_steps

    koopman_steps = config.loss_fn.koopman_steps
    repeat_steps = config.loss_fn.repeat_steps

    assert num_steps == koopman_steps * repeat_steps

    loss_terms = ["autoencoder_loss", "koop_loss", "sphere_loss", "deg_loss", "ind_loss"]
    loss_weights = {term: configured_weight(term) for term in loss_terms}

    def loss_fn(model, batch, rng):
        u_0, u_traj = batch

        v = model.v/jnp.linalg.norm(model.v, axis=0)

        u_koop_pred = model.koopman(model.encode(u_0), koopman_steps=koopman_steps)
        u_traj_encoded = model.encode(u_traj)
        u_traj_reconstructed = model.decode(u_traj_encoded)

        autoencoder_diff = u_traj_reconstructed - u_traj
        autoencoder_loss = (autoencoder_diff*autoencoder_diff.conj()).real.sum(tuple(range(1, u_traj.ndim))).mean(0) # mean over batch, sum over time and channels

        loss_terms = {
            "sphere_loss": (((u_traj_encoded**2).sum(-1)-model.r)**2).sum(-1).mean(0),
            "deg_loss": ((u_traj_encoded @ v)**2).sum((-1, -2)).mean(0),
            "koop_loss": ((u_koop_pred - u_traj_encoded)**2).sum((-1, -2)).mean(0),
            "ind_loss": ((v.T@v-jnp.eye(v.shape[1]))**2).sum(), # commented out in their GitHub code, but included in the paper
            "autoencoder_loss": autoencoder_loss
        }

        total_loss = jnp.sum(
            jnp.stack([loss_weights[name] * loss_terms[name] for name in loss_terms])
        )

        # Not trained on: the error of the decoded rollout, as the FNO stepper's
        # u_loss, to select the best model on.
        spatial_axes = tuple(range(-2, -model.spatial_dims-2, -1))
        prediction_loss = mse(model.decode(u_koop_pred), u_traj, axis=spatial_axes).mean()

        metrics = {"total_loss": total_loss} | loss_terms | {"prediction_loss": prediction_loss}

        return total_loss, (loss_terms, metrics)

    loss_fn.training_metrics = ["total_loss"] + loss_terms
    loss_fn.metrics = loss_fn.training_metrics + ["prediction_loss"]

    return loss_fn
