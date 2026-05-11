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
    koopman_target = "pooled"
    koopman_normalized = getattr(config.loss_fn, "koopman_normalized", False)
    koopman_stop_gradient = False
    use_nll = bool(getattr(config.loss_fn, "nll", False))


    assert num_steps == koopman_steps * repeat_steps

    def flatten_koopman_prediction(u_koop_pred):
        """
        If rollout is used during training, the koopman prediction will have shape (batch, koopman_steps, repeat_steps, ...), but
        the loss function expects (batch, num_steps, ...)
        """
        if isinstance(u_koop_pred, tuple):
            return tuple(flatten_koopman_prediction(x) for x in u_koop_pred)
        u_koop_pred = u_koop_pred.reshape(
            u_koop_pred.shape[0],
            -1,
            *u_koop_pred.shape[3:],
        )
        return u_koop_pred

    def latent_error(pred, target):
        if isinstance(pred, tuple):
            errors = [latent_error(p, t) for p, t in zip(pred, target, strict=True)]
            return jnp.mean(jnp.stack(errors))
        diff = pred - target
        numerator = (diff.conj() * diff).real.mean()
        if not koopman_normalized:
            return numerator
        denominator = stop_gradient((target.conj() * target).real.mean()) + 1e-6
        return numerator / denominator

    loss_weights = {
        "autoencoder_loss": configured_weight("autoencoder_loss"),
        "u_loss": configured_weight("u_loss"),
        "koop_loss": configured_weight("koop_loss", 10.0),
    }
    if use_nll:
        loss_weights["nll_loss"] = configured_weight("nll_loss", 1.0)
    latent_l2_weight = configured_weight("latent_l2_loss", 0.0)
    latent_mean_weight = configured_weight("latent_mean_loss", 0.0)
    if latent_l2_weight != 0.0:
        loss_weights["latent_l2_loss"] = latent_l2_weight
    if latent_mean_weight != 0.0:
        loss_weights["latent_mean_loss"] = latent_mean_weight

    def latent_squared_magnitude(latent):
        if isinstance(latent, tuple):
            values = [latent_squared_magnitude(x) for x in latent]
            return jnp.mean(jnp.stack(values))
        return (latent.conj() * latent).real.mean()

    def latent_mean_magnitude(latent):
        if isinstance(latent, tuple):
            values = [latent_mean_magnitude(x) for x in latent]
            return jnp.mean(jnp.stack(values))
        channel_mean = latent.mean(axis=tuple(range(latent.ndim - 1)))
        return (channel_mean.conj() * channel_mean).real.mean()

    def loss_fn(model, batch, rng=nnx.Rngs(0)):
        u_0, u_traj = batch
        u_pred = model(u_0, koopman_steps=koopman_steps, repeat_steps=repeat_steps, backprop_steps=backprop_steps, sow=True)

        intermediates = nnx.pure(nnx.pop(model, nnx.Intermediate))
        u_koop_pred = flatten_koopman_prediction(intermediates.u_koopman)
        if use_nll:
            u_traj_encoded, ldj = model.encode_and_ldj(u_traj)
        else:
            u_traj_encoded = model.encode(u_traj)
            ldj = None
        if koopman_target == "pooled":
            u_koop_pred = model.koopman_loss_target(u_koop_pred)
            u_koop_target = model.koopman_loss_target(u_traj_encoded)
        elif koopman_target == "full":
            u_koop_target = u_traj_encoded
        else:
            raise ValueError("loss_fn.koopman_target must be 'full' or 'pooled'.")
        u_koop_target = stop_gradient(u_koop_target) if koopman_stop_gradient else u_koop_target

        spatial_axes = tuple(range(-2, -model.spatial_dims-2, -1))
        if loss_weights["autoencoder_loss"] == 0.0:
            autoencoder_loss = jnp.asarray(0.0, dtype=u_pred.real.dtype)
        else:
            u_traj_autoencoded = model.autoencode(u_traj)
            autoencoder_loss = error_metric(u_traj_autoencoded, u_traj, axis=spatial_axes).mean()
        u_loss = error_metric(u_pred, u_traj, axis = spatial_axes).mean()
        koop_loss = latent_error(u_koop_pred, u_koop_target)

        loss_terms = {
            "autoencoder_loss": autoencoder_loss,
            "u_loss": u_loss,
            "koop_loss": koop_loss,
        }
        if use_nll:
            loss_terms["nll_loss"] = model.nll(u_traj_encoded, ldj)
        if latent_l2_weight != 0.0:
            loss_terms["latent_l2_loss"] = latent_squared_magnitude(u_traj_encoded)
        if latent_mean_weight != 0.0:
            loss_terms["latent_mean_loss"] = latent_mean_magnitude(u_traj_encoded)

        total_loss = sum(jax.tree.map(lambda x, y : x*y, loss_weights, loss_terms).values())

        metrics = loss_terms | {"total_loss": total_loss}

        return total_loss, (loss_terms, metrics)

    loss_fn.metrics = [  # ty:ignore[unresolved-attribute]
        "total_loss",
        "autoencoder_loss",
        "u_loss",
        "koop_loss",
    ]
    if use_nll:
        loss_fn.metrics.append("nll_loss")
    if latent_l2_weight != 0.0:
        loss_fn.metrics.append("latent_l2_loss")
    if latent_mean_weight != 0.0:
        loss_fn.metrics.append("latent_mean_loss")

    return loss_fn
