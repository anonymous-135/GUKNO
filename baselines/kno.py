"""Koopman neural operator (KNO), ported from KoopmanLab to JAX/Flax NNX.

Reference: W. Xiong et al., "Koopman neural operator as a mesh-free solver of
non-linear partial differential equations", arXiv:2301.10022, and the authors'
library https://github.com/Koopman-Laboratory/KoopmanLab
(``koopmanlab/models/kno.py``, classes ``KNO1d`` and ``KNO2d`` with the "MLP"
autoencoder). One application of the model is one time step:

    z0 = tanh(E u)                      E: pointwise linear lift to ``operator_size``
    z  = z0; repeat ``decompose`` times: z = z + K z
    u' = D tanh(W z0 + z)               W: pointwise linear, D: pointwise linear

K is the Koopman operator: a Fourier transform, one complex matrix per kept
mode acting on the channels, and the inverse transform (higher modes are
zeroed). In 2D the same matrices act on both kept corners of the spectrum, as
in the authors' code. The reconstruction ``D tanh(E u)`` enters the loss.

Differences from the authors' setup, chosen to match the other baselines here:
the input is one state (their ``t_in`` history is the channel axis here, so
``t_in`` = 1), and a complex state (NLS) is fed as two real channels.
"""

from functools import partial

from flax import nnx
import interpax
import jax
import jax.numpy as jnp
from jax.lax import stop_gradient

from gukno.utils.complex_real_conversion import complex_to_real, real_to_complex


def _torch_linear_init(fan_in):
    """PyTorch's default Linear/Conv init: U(-1/sqrt(fan_in), 1/sqrt(fan_in))."""
    bound = 1.0 / jnp.sqrt(fan_in)

    def init(key, shape, dtype=jnp.float32):
        return jax.random.uniform(key, shape, dtype, -bound, bound)

    return init


def _pointwise_linear(in_features, out_features, rngs):
    init = _torch_linear_init(in_features)
    return nnx.Linear(in_features, out_features, kernel_init=init, bias_init=init, rngs=rngs)


class KoopmanOperator(nnx.Module):
    """Mode-wise complex channel mixing in Fourier space (``Koopman_Operator1D/2D``)."""

    def __init__(self, operator_size, modes, spatial_dims, *, rngs):
        if spatial_dims not in (1, 2):
            raise ValueError(f"KNO supports 1 or 2 spatial dimensions, got {spatial_dims}.")
        self.spatial_dims = spatial_dims
        self.modes = int(modes)
        shape = (operator_size, operator_size) + (self.modes,) * spatial_dims
        scale = 1.0 / (operator_size * operator_size)
        # torch.rand(..., dtype=cfloat): real and imaginary parts uniform on [0, 1).
        # Stored as two real arrays (portable checkpoints; one optimizer path).
        self.real = nnx.Param(scale * jax.random.uniform(rngs.params(), shape))
        self.imag = nnx.Param(scale * jax.random.uniform(rngs.params(), shape))

    def __call__(self, z):
        """z: (batch, spatial..., operator_size), real."""
        m = self.modes
        weights = self.real[...] + 1j * self.imag[...]
        if self.spatial_dims == 1:
            n = z.shape[1]
            if m > n // 2 + 1:
                raise ValueError(f"{m} modes exceed the {n // 2 + 1} of a grid of {n}.")
            z_ft = jnp.fft.rfft(z, axis=1)
            out = jnp.einsum("bmi,iom->bmo", z_ft[:, :m], weights)
            out = jnp.pad(out, ((0, 0), (0, z_ft.shape[1] - m), (0, 0)))
            return jnp.fft.irfft(out, n=n, axis=1)
        nx, ny = z.shape[1], z.shape[2]
        if 2 * m > nx or m > ny // 2 + 1:
            raise ValueError(f"{m} modes do not fit a {nx} x {ny} grid.")
        z_ft = jnp.fft.rfft2(z, axes=(1, 2))
        low = jnp.einsum("bxyi,ioxy->bxyo", z_ft[:, :m, :m], weights)
        high = jnp.einsum("bxyi,ioxy->bxyo", z_ft[:, -m:, :m], weights)
        out = jnp.zeros_like(z_ft).at[:, :m, :m].set(low).at[:, -m:, :m].set(high)
        return jnp.fft.irfft2(out, s=(nx, ny), axes=(1, 2))


class KNO(nnx.Module):
    def __init__(
        self,
        spatial_dims=1,
        channels=1,
        complex_valued=False,
        operator_size=32,
        modes=16,
        decompose=8,
        linear_type=True,
        dt=1.0,
        *,
        rngs,
    ):
        self.complex_valued = bool(complex_valued)
        in_features = channels * (2 if complex_valued else 1)
        self.enc = _pointwise_linear(in_features, operator_size, rngs)
        self.dec = _pointwise_linear(operator_size, in_features, rngs)
        self.koopman_layer = KoopmanOperator(operator_size, modes, spatial_dims, rngs=rngs)
        # The authors' ``w0`` (a 1x1 convolution). Named ``hidden_layers`` so that
        # Muon treats it as the hidden weight matrix, as in the other models;
        # every other parameter uses Muon's Adam fallback.
        self.hidden_layers = _pointwise_linear(operator_size, operator_size, rngs)
        self.decompose = int(decompose)
        self.linear_type = bool(linear_type)
        self.spatial_dims = spatial_dims
        self.channels = channels
        self.dt = dt

    def _to_real(self, u):
        return complex_to_real(u) if self.complex_valued else u

    def _from_real(self, v):
        return real_to_complex(v) if self.complex_valued else v

    def reconstruct(self, u):
        """D tanh(E u): the autoencoder's reconstruction of u."""
        return self._from_real(self.dec(jnp.tanh(self.enc(self._to_real(u)))))

    def step(self, u):
        """u: (batch, spatial..., channels) -> the state one time step later."""
        z0 = jnp.tanh(self.enc(self._to_real(u)))
        z = z0
        for _ in range(self.decompose):
            z1 = self.koopman_layer(z)
            z = z + z1 if self.linear_type else jnp.tanh(z + z1)
        z = jnp.tanh(self.hidden_layers(z0) + z)
        return self._from_real(self.dec(z))

    def _scan_step(self, u_0, should_stop_gradient):
        u_0 = jax.lax.select(should_stop_gradient, stop_gradient(u_0), u_0)
        u_next = self.step(u_0)
        return u_next, (u_next, self.reconstruct(u_0))

    def rollout(self, u, steps, backprop_steps):
        """(predictions, reconstructions of each step's input), both (batch, steps, ...).

        Gradients are cut every ``backprop_steps`` steps (-1: never), as for the
        FNO stepper.
        """
        if backprop_steps != -1 and backprop_steps <= 0:
            raise ValueError(f"backprop_steps must be positive or -1, got {backprop_steps}.")
        should_stop_gradient = jnp.zeros((steps,), dtype=bool)
        if backprop_steps != -1:
            should_stop_gradient = should_stop_gradient.at[backprop_steps::backprop_steps].set(True)
        state_axes = nnx.StateAxes({...: nnx.Carry})
        _, (u_sequence, reconstructions) = nnx.scan(
            partial(KNO._scan_step),
            in_axes=(state_axes, nnx.Carry, 0),
            out_axes=(nnx.Carry, 1),
            length=steps,
        )(self, u, should_stop_gradient)
        return u_sequence, reconstructions

    @partial(nnx.jit, static_argnames=("steps", "backprop_steps"))
    def __call__(self, u, steps=2, backprop_steps=1):
        return self.rollout(u, steps, backprop_steps)[0]

    def inference(self, u_0, t, interpolation_method="linear"):
        """u_0: (batch, spatial..., channels); t: (timepoints,) -> (batch, timepoints, ...)."""
        t = jnp.asarray(t)
        if t.ndim != 1 or t.shape[0] == 0:
            raise ValueError("t must be a non-empty 1D array.")
        time_indices = jnp.rint(t / self.dt).astype(jnp.int32)
        on_model_grid = bool(jnp.allclose(t, time_indices * self.dt))
        steps = int(jnp.max(time_indices)) if on_model_grid else int(jnp.ceil(jnp.max(t) / self.dt))
        u_pred = self(u_0, steps=steps, backprop_steps=steps)  # ty:ignore[unknown-argument]
        u_pred = jnp.concatenate([u_0[:, None], u_pred], axis=1)
        if on_model_grid:
            return u_pred[:, time_indices]
        t_knots = jnp.arange(0, steps + 1, dtype=t.dtype) * self.dt
        u_interp = interpax.interp1d(t, t_knots, jnp.moveaxis(u_pred, 1, 0),  # ty:ignore[invalid-argument-type]
                                     method=interpolation_method)
        return jnp.moveaxis(u_interp, 0, 1)
