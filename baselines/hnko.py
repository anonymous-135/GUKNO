from flax import nnx
import interpax
import jax
import jax.numpy as jnp
from jax import random
from gukno.utils.complex_real_conversion import complex_to_real, real_to_complex
from gukno.networks.mlp import MLP
from gukno.networks.autoencoder import AutoEncoder
from gukno.matrices.stiefel import StiefelMatrix
import math
from gukno.utils.kernel_inits import get_kernel_init
from jax.lax import stop_gradient
from functools import partial

default_kernel_init = get_kernel_init("he_normal")

"""
This module is provided for reference.
It implements the HNKO architecture as described in the paper
Learning Hamiltonian neural Koopman operator and simultaneously sustaining and discovering conservation laws
https://journals.aps.org/prresearch/abstract/10.1103/PhysRevResearch.6.L012031

We use MLPs with skip connections for the autoencoder, for a fairer comparison with the FNO networks.
Our implementation uses a statically known number of steps to compute the evolution with fixed time steps.
This is unlike GUKNO, where the model is continuous in time and can take temporal meshes of any size.
"""

class HNKO(nnx.Module):
    def __init__(
            self,
            koopman_dim = 84, # dimension of the Koopman matrix
            spatial_discretization = (64,),
            channels = 1, # number of channels in the input data
            r = 1., # radius of the sphere embedding
            q = 42, # degrees of freedom for the augmented state
            stiefel_method = 'exp', # which orthogonal map to use in the unitary Koopman matrix ('cayley', 'exp' ...)
            encoder_args = {
                "hidden_dim": 120, # from HNKO paper
                "num_layers": 5, # from HNKO paper
                "activation": nnx.tanh, # from HNKO paper
            }, # custom arguments dict for the encoder FNO
            decoder_args = {
                "hidden_dim": 120, # from HNKO paper
                "num_layers": 4, # from HNKO paper
                "activation": nnx.tanh, # from HNKO paper
            }, # custom arguments dict for the decoder FNO
            complex_valued = False, # whether the PDE state is complex-valued
            convert_complex_to_real = None, # whether to convert complex-valued PDE state to real-valued
            kernel_init = default_kernel_init,
            dt = 1.0,
            koopman_steps = None,
            periodic = True,
            *,
            rngs,
        ):
        if convert_complex_to_real is None:
            convert_complex_to_real = complex_valued
        if q is None:
            # q is set to middle of bounds
            q = ((koopman_dim - koopman_dim//2 -1) + (koopman_dim-2))//2
        #ensure q is within bounds
        q = min(max(q, koopman_dim - koopman_dim//2 -1), koopman_dim-2)
        complex_valued = complex_valued and not convert_complex_to_real
        self.convert_complex_to_real = convert_complex_to_real
        self.complex_to_real = complex_to_real if convert_complex_to_real else nnx.identity
        self.real_to_complex = real_to_complex if convert_complex_to_real else nnx.identity
        self.r = nnx.Param(jnp.array([r])) # radius of the embedded sphere
        self.v = nnx.Param(random.normal(rngs.params(), (koopman_dim,q))) # to restrict freedom degree of the augmented state

        encoder = MLP(
            math.prod(spatial_discretization)*channels*(2 if convert_complex_to_real else 1),
            koopman_dim,
            rngs = rngs,
            complex_input = False,
            complex_output = False,
            kernel_init = kernel_init,
            **encoder_args,
        )

        decoder = MLP(
            koopman_dim,
            math.prod(spatial_discretization)*channels*(2 if convert_complex_to_real else 1),
            rngs = rngs,
            complex_input = False,
            complex_output = False,
            kernel_init = kernel_init,
            **decoder_args,
        )

        self.autoencoder = AutoEncoder(encoder, decoder)

        self.koopman_matrix = StiefelMatrix(
            koopman_dim,
            koopman_dim,
            method=stiefel_method,
            rngs = rngs,
        )

        self.channels = channels
        self.spatial_dims = len(spatial_discretization)
        self.spatial_discretization = spatial_discretization
        self.complex_valued = complex_valued
        self.dt = dt
        self.koopman_steps = koopman_steps
        self.periodic = periodic

    def _resample_spatial(self, u, spatial_discretization, interpolation_method="akima"):
        spatial_shape = tuple(u.shape[1:-1])
        target_shape = tuple(spatial_discretization)
        if spatial_shape == target_shape:
            return u

        if len(target_shape) != self.spatial_dims:
            raise ValueError(
                f"Expected {self.spatial_dims} spatial dimensions, got target shape {target_shape}."
            )

        values = jnp.moveaxis(u, tuple(range(1, 1 + self.spatial_dims)), tuple(range(self.spatial_dims)))

        if self.spatial_dims == 1:
            x = jnp.linspace(0.0, 1.0, spatial_shape[0])
            xq = jnp.linspace(0.0, 1.0, target_shape[0])
            values = interpax.interp1d(
                xq,
                x,
                values,
                method=interpolation_method,
                extrap=True,
            )
        elif self.spatial_dims == 2:
            x = jnp.linspace(0.0, 1.0, spatial_shape[0])
            y = jnp.linspace(0.0, 1.0, spatial_shape[1])
            xq, yq = jnp.meshgrid(
                jnp.linspace(0.0, 1.0, target_shape[0]),
                jnp.linspace(0.0, 1.0, target_shape[1]),
                indexing="ij",
            )
            values = interpax.interp2d(
                xq.ravel(),
                yq.ravel(),
                x,
                y,
                values,
                method=interpolation_method,
                extrap=True,
            ).reshape(*target_shape, *values.shape[2:])
        elif self.spatial_dims == 3:
            x = jnp.linspace(0.0, 1.0, spatial_shape[0])
            y = jnp.linspace(0.0, 1.0, spatial_shape[1])
            z = jnp.linspace(0.0, 1.0, spatial_shape[2])
            xq, yq, zq = jnp.meshgrid(
                jnp.linspace(0.0, 1.0, target_shape[0]),
                jnp.linspace(0.0, 1.0, target_shape[1]),
                jnp.linspace(0.0, 1.0, target_shape[2]),
                indexing="ij",
            )
            values = interpax.interp3d(
                xq.ravel(),
                yq.ravel(),
                zq.ravel(),
                x,
                y,
                z,
                values,
                method=interpolation_method,
                extrap=True,
            ).reshape(*target_shape, *values.shape[3:])
        else:
            raise ValueError(f"Unsupported spatial_dims={self.spatial_dims}.")

        return jnp.moveaxis(values, tuple(range(self.spatial_dims)), tuple(range(1, 1 + self.spatial_dims)))

    def _scan_step(self, u_0, should_stop_gradient, koopman_steps=4, sow = True):
        u_0 = jax.lax.select(should_stop_gradient, stop_gradient(u_0), u_0)
        u_sequence = self.step(u_0, koopman_steps=koopman_steps, sow=sow)
        u_next = u_sequence[:, -1]
        return u_next, u_sequence

    def _scan_koopman_step(self, z, _):
        z_next = self.koopman_matrix(z)
        return z_next, z_next

    def step(self, u_0, koopman_steps=4, sow = True):
        u_0_encoded = self.encode(u_0)
        u_koopman = self.koopman(u_0_encoded, koopman_steps)
        if sow:
            self.sow(nnx.Intermediate, "u_koopman", u_koopman, reduce_fn = lambda xs, x: x)
        u_decoded = self.decode(u_koopman)
        return u_decoded

    def koopman(self, u_encoded, koopman_steps = 4):
        state_axes = nnx.StateAxes({...: nnx.Carry})

        _, u_koopman_sequence = nnx.scan(
            HNKO._scan_koopman_step,
            in_axes=(state_axes, nnx.Carry, None),
            out_axes=(nnx.Carry, 1),
            length=koopman_steps,
        )(self, u_encoded, None)

        return u_koopman_sequence

    @partial(nnx.jit, static_argnames=["koopman_steps", "repeat_steps", "backprop_steps", "sow"])
    def __call__(self, u, koopman_steps=4, repeat_steps = 1, backprop_steps = 4, sow = False):
        state_axes = nnx.StateAxes({nnx.Intermediate: 1, ...: nnx.Carry})
        should_stop_gradient = jnp.zeros((repeat_steps,), dtype=bool)#.at[1::backprop_steps//koopman_steps].set(True)

        _, u_traj = nnx.scan(
                partial(HNKO._scan_step, koopman_steps=koopman_steps, sow=sow),
                in_axes=(state_axes, nnx.Carry, 0),
                out_axes=(nnx.Carry, 1),
                length=repeat_steps,
        )(self, u, should_stop_gradient)

        if sow:
            value = nnx.pop(self, nnx.Intermediate)["u_koopman"]
            value = value.reshape(value.shape[0], -1, *value.shape[3:])  # ty:ignore[call-non-callable, no-matching-overload, unresolved-attribute]
            self.sow(nnx.Intermediate, "u_koopman", value, reduce_fn = lambda xs, x: x)

        return u_traj.reshape(u_traj.shape[0], -1, *u_traj.shape[3:])

    def encode(self, x):
        x = self.complex_to_real(x)
        x = x.reshape(*x.shape[:-1-self.spatial_dims], -1) # flatten spatial dims and channels
        y = self.autoencoder.encode(x)
        return y

    def decode(self, x):
        x = self.autoencoder.decode(x)
        x = x.reshape(*x.shape[:-1], *self.spatial_discretization, self.channels * (2 if self.convert_complex_to_real else 1)) # reshape the last axis
        x = self.real_to_complex(x)
        return x

    def inference(self, u_0, t, interpolation_method="linear", koopman_steps=None):
        """
        Evolve the system from initial state u_0 over requested time points.

        u_0: (batch, spatial..., channels)
        t: (timepoints,)
        returns: (batch, timepoints, spatial..., channels)
        """
        t = jnp.asarray(t)
        if t.ndim != 1 or t.shape[0] == 0:
            raise ValueError("t must be a non-empty 1D array.")

        output_spatial_discretization = tuple(u_0.shape[1:-1])
        u_0 = self._resample_spatial(
            u_0,
            self.spatial_discretization,
            interpolation_method=interpolation_method,
        )
        time_indices = jnp.rint(t / self.dt).astype(jnp.int32)
        on_model_grid = bool(jnp.allclose(t, time_indices * self.dt))
        steps = int(jnp.max(time_indices)) if on_model_grid else int(jnp.ceil(jnp.max(t) / self.dt))
        koopman_steps = getattr(self, "koopman_steps", None) if koopman_steps is None else koopman_steps
        koopman_steps = steps if koopman_steps is None else koopman_steps
        if koopman_steps <= 0:
            raise ValueError(f"koopman_steps must be positive or None, got {koopman_steps}.")

        repeat_steps = max(1, (steps + koopman_steps - 1) // koopman_steps)
        rollout_steps = koopman_steps * repeat_steps

        u_pred = self(
            u_0,
            koopman_steps=koopman_steps,
            repeat_steps=repeat_steps,
            backprop_steps=koopman_steps,
            sow=False,
        )
        u_pred = jnp.concatenate([u_0[:, None], u_pred], axis=1)
        if on_model_grid:
            u_pred_interpolated = u_pred[:, time_indices]
        else:
            t_knots = jnp.arange(0, rollout_steps + 1) * self.dt
            u_pred_interpolated = interpax.interp1d(
                t,
                t_knots,
                jnp.moveaxis(u_pred, 1, 0),
                method=interpolation_method,
            )
            u_pred_interpolated = jnp.moveaxis(u_pred_interpolated, 0, 1)

        if output_spatial_discretization != tuple(self.spatial_discretization):
            batch_size, timepoints = u_pred_interpolated.shape[:2]
            u_pred_interpolated = self._resample_spatial(
                u_pred_interpolated.reshape(batch_size * timepoints, *u_pred_interpolated.shape[2:]),
                output_spatial_discretization,
                interpolation_method=interpolation_method,
            ).reshape(batch_size, timepoints, *output_spatial_discretization, u_pred_interpolated.shape[-1])
        return u_pred_interpolated
