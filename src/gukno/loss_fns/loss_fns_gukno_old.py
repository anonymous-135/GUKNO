import jax
import jax.numpy as jnp
from flax import nnx
from jax.lax import stop_gradient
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

    koopman_steps = config.loss_fn.koopman_steps
    repeat_steps = config.loss_fn.repeat_steps
    backprop_steps = config.loss_fn.backprop_steps

    loss_weights = {
        "autoencoder_loss": configured_weight("autoencoder_loss"),
        "u_loss": configured_weight("u_loss"),
        "koop_loss": configured_weight("koop_loss", 10.0),
    }

    assert num_steps == koopman_steps * repeat_steps

    def flatten_koopman_prediction(u_koop_pred):
        if u_koop_pred.ndim != 4:
            raise ValueError(
                "Expected sown u_koopman to have shape "
                "(batch, repeat, koopman_steps, koopman_dim), got "
                f"{u_koop_pred.shape}."
            )
        u_koop_pred = u_koop_pred.reshape(
            u_koop_pred.shape[0],
            u_koop_pred.shape[1] * u_koop_pred.shape[2],
            u_koop_pred.shape[3],
        )
        if u_koop_pred.shape[1] != num_steps:
            raise ValueError(
                f"Flattened u_koopman time length {u_koop_pred.shape[1]} "
                f"does not match configured num_steps {num_steps}."
            )
        return u_koop_pred

    def apply_to_trajectory(fn, u_traj):
        batch_size, time_steps = u_traj.shape[:2]
        flat_u = u_traj.reshape(batch_size * time_steps, *u_traj.shape[2:])
        flat_out = fn(flat_u)
        return jax.tree.map(
            lambda x: x.reshape(batch_size, time_steps, *x.shape[1:]), flat_out
        )

    def loss_fn(model, batch, rng=nnx.Rngs(0)):
        u_0, u_traj = batch
        #noise = random.normal(rng(), u_0.shape, dtype=u_0.dtype)*1e-2
        u_pred = model(u_0, koopman_steps=koopman_steps, repeat_steps=repeat_steps, backprop_steps=backprop_steps, sow=True)

        intermediates = nnx.pop(model, nnx.Intermediate)
        u_koop_pred = flatten_koopman_prediction(intermediates.u_koopman)
        u_traj_encoded = apply_to_trajectory(model.encode, u_traj)
        u_koop_target = model.koopman_loss_target(u_traj_encoded)
        if u_koop_target.ndim != 3:
            raise ValueError(
                "Expected Koopman target to have shape "
                "(batch, time, koopman_dim), got "
                f"{u_koop_target.shape}."
            )
        if u_koop_pred.shape != u_koop_target.shape:
            raise ValueError(
                f"Koopman prediction shape {u_koop_pred.shape} does not match "
                f"target shape {u_koop_target.shape}."
            )

        spatial_axes = tuple(range(-2, -model.spatial_dims-2, -1))
        u_traj_autoencoded = apply_to_trajectory(model.autoencode, u_traj)
        autoencoder_loss = error_metric(u_traj_autoencoded, u_traj, axis=spatial_axes).mean()


        # compute loss terms
        # take mean over batch dimension leaving the time dimension

        #observables = integrate(u_traj_encoded, spatial_axes)
        #sphere_loss = (((observables.conj() * observables).real - 1.)**2).mean()

        loss_terms_per_time = {
            "u_loss": error_metric(u_pred, u_traj, axis = spatial_axes).mean((0, -1)),
            "koop_loss": error_metric(u_koop_pred, stop_gradient(u_koop_target), axis=-1).mean(0),
        }

        loss_terms = jax.tree.map(jnp.mean, loss_terms_per_time)| {"autoencoder_loss": autoencoder_loss}#, "regularization_loss": regularization_loss}

        total_loss = jnp.sum(
            jnp.stack([loss_weights[name] * loss_terms[name] for name in loss_terms])
        )

        metrics = loss_terms | {"total_loss": total_loss}

        return total_loss, (loss_terms, metrics)

    loss_fn.metrics = ["total_loss", "autoencoder_loss", "u_loss", "koop_loss"]#, "regularization_loss"]#, "sphere_loss"]  # ty:ignore[unresolved-attribute]

    return loss_fn

#continuity_loss = error_metric(u_koop_pred[:,koopman_steps::koopman_steps], u_0_encoded_pred[:, 1:], model.spatial_dims).mean()
