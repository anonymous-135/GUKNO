from __future__ import annotations

from flax import nnx
import jax
from jax.lax import stop_gradient

from .koopman import is_discrete_koopman, make_koopman_matrix


def _flatten_rollout_array(x):
    return x.reshape(x.shape[0], -1, *x.shape[3:])


def _stop_gradient_array(x, should_stop_gradient):
    return jax.lax.select(should_stop_gradient, stop_gradient(x), x)


def aggregate_latent(autoencoder, latent):
    if hasattr(autoencoder, "aggregate"):
        return autoencoder.aggregate(latent)
    return autoencoder.functional.aggregate(latent)


class FunctionLatentEvolutionNetwork(nnx.Module):
    """
    The latent state is a function, with shape (batch, *spatial_dims, channels),
    and the latent evolution network is applied to the channel dimension.
    """

    def __init__(self, dim: int, *, aggregation_fn, koopman_kwargs):
        self.koopman = make_koopman_matrix(dim, aggregation_fn=aggregation_fn, **koopman_kwargs)

    @property
    def primary_koopman(self):
        return self.koopman

    @property
    def is_discrete(self) -> bool:
        return is_discrete_koopman(self.koopman)

    def spectral_context(self, encoded):
        if hasattr(self.koopman, "spectral_context"):
            return self.koopman.spectral_context(encoded)
        return None

    def evolve(self, encoded, t, spectral_context=None):
        if spectral_context is None:
            return self.koopman(encoded, t)
        return self.koopman(encoded, t, spectral_context=spectral_context)

    def decode(self, autoencoder, latent, resolution=None):
        del resolution
        return autoencoder.decode(latent)

    def last_step(self, latent):
        return latent[:, -1]

    def flatten_rollout(self, latent):
        return _flatten_rollout_array(latent)

    def stop_gradient(self, latent, should_stop_gradient):
        return _stop_gradient_array(latent, should_stop_gradient)

    def koopman_loss_target(self, autoencoder, latent):
        return aggregate_latent(autoencoder, latent)
