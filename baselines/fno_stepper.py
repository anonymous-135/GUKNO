from flax import nnx
import interpax
import jax
import jax.numpy as jnp
from gukno.utils.complex_real_conversion import complex_to_real, real_to_complex
from gukno.networks.backbones.fno import FNO
from gukno.networks.embeddings import SinusoidalEmbedding as PositionalEmbedding
from gukno.utils.kernel_inits import get_kernel_init
from functools import partial
from jax.lax import stop_gradient

default_kernel_init = get_kernel_init("he_normal")

"""
This module is provided for reference.
It implements a discrete-time FNO for the PDE state evolution.
It evolves the state one time step at a time, using a fixed time step.
"""

class FNOStepper(nnx.Module):
    def __init__(
            self,
            temporal_resolution = 65,
            spatial_dims = 1,
            channels = 1, # number of channels in the input data
            fno_args = {}, # custom arguments dict for the FNO
            complex_valued = False, # whether the PDE state is complex-valued.
            complex_weights = False, # whether the FNO should use complex weights, like a CVNN
            convert_complex_to_real = False, # whether to convert complex-valued PDE state to real-valued
            periodic_bcs = False, # whether the PDE state is periodic in space
            positional_encoding = True, # whether to use positional encoding
            kernel_init = default_kernel_init,
            positional_embedding_args = {
                "num_frequencies": 1,
                "embedding_type": "nerf",
            },
            dt = 1.0,
            *,
            rngs,
        ):
        complex_valued = complex_valued and not convert_complex_to_real
        self.complex_to_real = complex_to_real if convert_complex_to_real else nnx.identity
        self.real_to_complex = real_to_complex if convert_complex_to_real else nnx.identity

        self.pos_emb = PositionalEmbedding(spatial_dims, **positional_embedding_args)  # ty:ignore[invalid-argument-type]
        pos_emb_dim = spatial_dims * 2 * self.pos_emb.num_frequencies

        fno_input_dim = channels*(2 if convert_complex_to_real else 1) + pos_emb_dim
        fno_output_dim = channels*(2 if convert_complex_to_real else 1)

        self.fno = FNO(
            fno_input_dim,
            fno_output_dim,
            spatial_dims=spatial_dims,
            **fno_args,
            complex_weights = complex_weights,
            complex_input = complex_valued,
            complex_output = complex_valued,
            kernel_init = kernel_init,
            rngs=rngs,
        )

        self.channels = channels
        self.temporal_resolution = temporal_resolution
        self.spatial_dims = spatial_dims
        self.dt = dt
        #self.t = nnx.Variable(jnp.arange(1, temporal_resolution) * dt)

    def step(self, u : jax.Array) -> jax.Array:
        """
        u : (batch, spatial..., channels)
        returns: (batch, spatial..., channels)
        """
        u = self.complex_to_real(u)
        u = self.pos_emb(u)
        u = self.fno(u)
        u = self.real_to_complex(u)
        return u

    def _scan_step(self, u_0, should_stop_gradient):
        """Wrapper to make step compatible with scan."""
        u_0 = jax.lax.select(should_stop_gradient, stop_gradient(u_0), u_0)
        u_next = self.step(u_0) # (B, 16, S, C)
        return u_next, u_next

    @partial(nnx.jit, static_argnames=("steps", "backprop_steps"))
    def __call__(self, u, steps = 2, backprop_steps = 1): # assume that t is sorted and a subset of self.t


        state_axes = nnx.StateAxes({...: nnx.Carry})

        # Truncate gradients every `backprop_steps` steps; -1 disables truncation.
        if backprop_steps != -1 and backprop_steps <= 0:
            raise ValueError(f"backprop_steps must be positive or -1, got {backprop_steps}.")
        should_stop_gradient = jnp.zeros((steps,), dtype=bool)
        if backprop_steps != -1:
            should_stop_gradient = should_stop_gradient.at[
                backprop_steps::backprop_steps
            ].set(True)

        _, u_sequence = nnx.scan(
            partial(FNOStepper._scan_step),
            in_axes=(state_axes, nnx.Carry, 0),
            out_axes=(nnx.Carry, 1),
            length=steps,
        )(self, u, should_stop_gradient)

        return u_sequence

    def inference(self, u_0, t, interpolation_method="linear"):
        """
        Evolve the system from initial state u_0 over requested time points.

        u_0: (batch, spatial..., channels)
        t: (timepoints,)
        returns: (batch, timepoints, spatial..., channels)
        """
        t = jnp.asarray(t)
        if t.ndim != 1 or t.shape[0] == 0:
            raise ValueError("t must be a non-empty 1D array.")

        time_indices = jnp.rint(t / self.dt).astype(jnp.int32)
        on_model_grid = bool(jnp.allclose(t, time_indices * self.dt))
        steps = int(jnp.max(time_indices)) if on_model_grid else int(jnp.ceil(jnp.max(t) / self.dt))
        t_knots = jnp.arange(0, steps + 1, dtype=t.dtype) * self.dt

        u_pred = self(u_0, steps=steps, backprop_steps=steps)  # ty:ignore[unknown-argument]
        u_pred = jnp.concatenate([u_0[:, None], u_pred], axis=1)  # (B, steps+1, spatial..., channels)
        if on_model_grid:
            return u_pred[:, time_indices]

        u_pred_interpolated = interpax.interp1d(
            t,
            t_knots,
            jnp.moveaxis(u_pred, 1, 0),  # ty:ignore[invalid-argument-type]
            method=interpolation_method,
        )
        return jnp.moveaxis(u_pred_interpolated, 0, 1)
