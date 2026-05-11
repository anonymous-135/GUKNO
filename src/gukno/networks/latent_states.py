from __future__ import annotations

from flax import nnx
import jax
import jax.numpy as jnp
from jax.lax import stop_gradient

from gukno.networks.koopman import is_discrete_koopman, make_koopman_matrix


def _flatten_rollout_array(x):
    return x.reshape(x.shape[0], -1, *x.shape[3:])


def _stop_gradient_array(x, should_stop_gradient):
    return jax.lax.select(should_stop_gradient, stop_gradient(x), x)


def _aggregate(autoencoder, latent):
    if hasattr(autoencoder, "aggregate"):
        return autoencoder.aggregate(latent)
    return autoencoder.functional.aggregate(latent)

class FunctionLatentState(nnx.Module):
    """Latent state Module for spatial-function Koopman observables."""

    kind = "function"

    def __init__(self, dim: int, *, aggregation_fn, koopman_kwargs):
        self.koopman = make_koopman_matrix(dim, aggregation_fn=aggregation_fn, **koopman_kwargs)

    @property
    def primary_koopman(self):
        return self.koopman

    @property
    def is_discrete(self) -> bool:
        return is_discrete_koopman(self.koopman)

    def evolve(self, encoded, t):
        return self.koopman(encoded, t)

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
        return _aggregate(autoencoder, latent)


class VectorLatentState(nnx.Module):
    """Latent state Module for aggregated vector Koopman observables."""

    kind = "vector"

    def __init__(self, dim: int, *, koopman_kwargs):
        self.koopman = make_koopman_matrix(dim, aggregation_fn=nnx.identity, **koopman_kwargs)

    @property
    def primary_koopman(self):
        return self.koopman

    @property
    def is_discrete(self) -> bool:
        return is_discrete_koopman(self.koopman)

    def evolve(self, encoded, t):
        return self.koopman(encoded, t)

    def decode(self, autoencoder, latent, resolution=None):
        if resolution is None:
            raise ValueError("Vector latent decoding requires a spatial resolution.")
        return autoencoder.decode(latent, resolution=resolution)

    def last_step(self, latent):
        return latent[:, -1]

    def flatten_rollout(self, latent):
        return _flatten_rollout_array(latent)

    def stop_gradient(self, latent, should_stop_gradient):
        return _stop_gradient_array(latent, should_stop_gradient)

    def koopman_loss_target(self, autoencoder, latent):
        del autoencoder
        return latent


class CombinedLatentState(nnx.Module):
    """Latent state Module for Fourier coefficients plus spatial functions."""

    kind = "combined"

    def __init__(
        self,
        *,
        fourier_feature_modes: int,
        latent_channels: int,
        koopman_kwargs,
    ):
        aggregate_other_axis = lambda y: jnp.mean(y, axis=-2)
        self.koopman_modes = make_koopman_matrix(
            fourier_feature_modes,
            aggregation_fn=aggregate_other_axis,
            **koopman_kwargs,
        )
        self.koopman_functions = make_koopman_matrix(
            latent_channels,
            aggregation_fn=aggregate_other_axis,
            **koopman_kwargs,
        )

    @property
    def primary_koopman(self):
        return self.koopman_functions

    @property
    def is_discrete(self) -> bool:
        return is_discrete_koopman(self.koopman_functions)

    def evolve(self, encoded, t):
        coeffs, functions = encoded
        evolved_coeffs = self.koopman_modes(jnp.moveaxis(coeffs, -2, -1), t)
        evolved_coeffs = jnp.moveaxis(evolved_coeffs, -1, -2)
        evolved_functions = self.koopman_functions(functions, t)
        return evolved_coeffs, evolved_functions

    def decode(self, autoencoder, latent, resolution=None):
        del resolution
        coeffs, functions = latent
        return autoencoder.decode(coeffs, functions)

    def last_step(self, latent):
        return tuple(x[:, -1] for x in latent)

    def flatten_rollout(self, latent):
        return tuple(_flatten_rollout_array(x) for x in latent)

    def stop_gradient(self, latent, should_stop_gradient):
        return tuple(_stop_gradient_array(x, should_stop_gradient) for x in latent)

    def koopman_loss_target(self, autoencoder, latent):
        del autoencoder
        return latent


def make_latent_state(kind: str, *, dim: int, autoencoder, koopman_kwargs):
    if kind == "function":
        return FunctionLatentState(
            dim,
            aggregation_fn=lambda latent: _aggregate(autoencoder, latent),
            koopman_kwargs=koopman_kwargs,
        )
    if kind == "vector":
        return VectorLatentState(dim, koopman_kwargs=koopman_kwargs)
    if kind == "combined":
        return CombinedLatentState(
            fourier_feature_modes=autoencoder.fourier_feature_modes,
            latent_channels=autoencoder.latent_channels,
            koopman_kwargs=koopman_kwargs,
        )
    raise ValueError("latent_state must be one of 'function', 'vector', or 'combined'.")
