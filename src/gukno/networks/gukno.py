from __future__ import annotations

from functools import partial
import logging

from flax import nnx
import jax
import jax.numpy as jnp

from gukno.networks.functionals_both import FunctionalAutoencoder as CombinedFunctionalAutoencoder
from gukno.networks.functionals_pointwise import FunctionalAutoencoder as PointwiseFunctionalAutoencoder
from gukno.networks.glow import GlowAutoencoder
from gukno.networks.inference import inference as run_inference
from gukno.networks.latent_states import make_latent_state
from gukno.networks.koopman import KOOPMAN_MATRIX_TYPES
from gukno.utils.kernel_inits import get_kernel_init


logger = logging.getLogger(__name__)

default_kernel_init = get_kernel_init("orthogonal")

LATENT_STATE_TYPES = {"function", "vector", "combined"}
AUTOENCODER_TYPES = {"functional", "glow"}


class GUKNO(nnx.Module):
    def __init__(
        self,
        koopman_dim=64,
        spatial_dims=1,
        channels=1,
        dropout=0.0,
        rank=0.85,
        koopman_matrix="unitary_factorized",
        complex_valued=False,
        convert_complex_to_real=False,
        stiefel_method="cayley",
        gram_matrix=True,
        encoder_args=None,
        decoder_args=None,
        autoencoder_args=None,
        kernel_init=default_kernel_init,
        eigval_network=True,
        eigval_network_type="mlp",
        eigval_w0=30.0,
        eigval_w0_initial=30.0,
        gram_identity_init=True,
        gram_dense_parameterization=True,
        stiefel_dense_parameterization=True,
        dt=1.0,
        dt_koop=jnp.inf,
        rollout_type="physical",
        latent_state="function",
        autoencoder_type="functional",
        norm=None,
        *,
        rngs,
    ):
        del norm
        if rollout_type not in {"physical", "latent", "no_rollout"}:
            raise ValueError(
                f"Unknown rollout_type '{rollout_type}'. Expected 'physical', 'latent', or 'no_rollout'."
            )
        if latent_state not in LATENT_STATE_TYPES:
            supported = ", ".join(sorted(LATENT_STATE_TYPES))
            raise ValueError(f"latent_state must be one of: {supported}.")
        if autoencoder_type not in AUTOENCODER_TYPES:
            supported = ", ".join(sorted(AUTOENCODER_TYPES))
            raise ValueError(f"autoencoder_type must be one of: {supported}.")
        if koopman_matrix not in KOOPMAN_MATRIX_TYPES:
            supported = ", ".join(sorted(KOOPMAN_MATRIX_TYPES))
            raise ValueError(f"koopman_matrix must be one of: {supported}.")
        if autoencoder_type == "glow" and latent_state != "function":
            raise ValueError("Glow autoencoder currently supports only the function latent state.")

        self.rollout_type = rollout_type
        self.latent_state_kind = latent_state
        self.autoencoder_type = autoencoder_type

        encoder_args = {} if encoder_args is None else encoder_args
        decoder_args = {} if decoder_args is None else decoder_args
        autoencoder_args = {} if autoencoder_args is None else dict(autoencoder_args)
        autoencoder_args.pop("vector_latent_state", None)

        complex_observables = "unitary" in koopman_matrix or "complex" in koopman_matrix
        complex_weights = complex_observables

        if autoencoder_type == "glow":
            self.autoencoder = GlowAutoencoder(
                spatial_dims=spatial_dims,
                channels=channels,
                latent_dim=koopman_dim,
                complex_valued=complex_valued,
                convert_complex_to_real=convert_complex_to_real,
                complex_latent=complex_observables,
                encoder_args=encoder_args,
                decoder_args=decoder_args,
                kernel_init=kernel_init,
                **autoencoder_args,
                rngs=rngs,
            )
        elif latent_state in {"function", "vector"}:
            self.autoencoder = PointwiseFunctionalAutoencoder(
                spatial_dims=spatial_dims,
                channels=channels,
                latent_dim=koopman_dim,
                complex_weights=complex_weights,
                complex_latent=complex_observables,
                complex_valued=complex_valued,
                convert_complex_to_real=convert_complex_to_real,
                encoder_args=encoder_args,
                decoder_args=decoder_args,
                vector_latent_state=latent_state == "vector",
                kernel_init=kernel_init,
                **autoencoder_args,
                rngs=rngs,
            )
        else:
            self.autoencoder = CombinedFunctionalAutoencoder(
                spatial_dims=spatial_dims,
                channels=channels,
                latent_dim=koopman_dim,
                complex_weights=complex_weights,
                complex_latent=complex_observables,
                complex_valued=complex_valued,
                convert_complex_to_real=convert_complex_to_real,
                encoder_args=encoder_args,
                decoder_args=decoder_args,
                kernel_init=kernel_init,
                **autoencoder_args,
                rngs=rngs,
            )

        koopman_kwargs = {
            "koopman_matrix": koopman_matrix,
            "rank": rank,
            "dropout": dropout,
            "complex_weights": complex_weights,
            "complex_input": complex_observables,
            "rngs": rngs,
            "method": stiefel_method,
            "gram_matrix": gram_matrix,
            "kernel_init": kernel_init,
            "eigval_network": eigval_network,
            "eigval_network_type": eigval_network_type,
            "eigval_w0": eigval_w0,
            "eigval_w0_initial": eigval_w0_initial,
            "gram_identity_init": gram_identity_init,
            "gram_dense_parameterization": gram_dense_parameterization,
            "stiefel_dense_parameterization": stiefel_dense_parameterization,
            "spatial_dims": spatial_dims,
        }
        self.latent_state = make_latent_state(
            latent_state,
            dim=koopman_dim,
            autoencoder=self.autoencoder,
            koopman_kwargs=koopman_kwargs,
        )
        self.koopman = self.latent_state.primary_koopman

        self.spatial_dims = spatial_dims
        self.spatial_axes = tuple(range(-2, -self.spatial_dims - 2, -1))
        self.dt = dt
        self.dt_koop = dt_koop

    def encode(self, u):
        return self.autoencoder.encode(u)

    def encode_and_ldj(self, u, ldj=0.0):
        if not hasattr(self.autoencoder, "encode_and_ldj"):
            raise ValueError("This autoencoder Adapter does not expose log-determinant Jacobians.")
        return self.autoencoder.encode_and_ldj(u, ldj)

    def decode(self, latent, resolution=None):
        return self.latent_state.decode(self.autoencoder, latent, resolution=resolution)

    def evolve_latent(self, encoded, t):
        return self.latent_state.evolve(encoded, t)

    def koopman_loss_target(self, encoded):
        return self.latent_state.koopman_loss_target(self.autoencoder, encoded)

    def autoencode(self, u):
        return self.autoencoder(u)

    def nll(self, z, ldj):
        if not hasattr(self.autoencoder, "nll"):
            raise ValueError("This autoencoder Adapter does not expose negative log-likelihood.")
        return self.autoencoder.nll(z, ldj)

    def _resolution_from_state(self, u):
        return u.shape[-self.spatial_dims - 1 : -1]

    def _latent_scan_step(self, latent_0, repeat_index, *, sow, koopman_steps, dt, backprop_steps):
        start_step = repeat_index * koopman_steps
        should_stop_gradient = False
        if backprop_steps is not None:
            should_stop_gradient = (start_step > 0) & (start_step % backprop_steps == 0)
        latent_0 = self.latent_state.stop_gradient(latent_0, should_stop_gradient)

        time = jnp.linspace(dt, dt * koopman_steps, koopman_steps)
        u_koopman = self.evolve_latent(latent_0, time)
        if sow:
            self.sow(
                nnx.Intermediate,
                "u_koopman",
                u_koopman,
                reduce_fn=lambda xs, x: x,
            )
        return self.latent_state.last_step(u_koopman), u_koopman

    def _latent_rollout(self, u, koopman_steps, repeat_steps, backprop_steps, sow, dt):
        state_axes = nnx.StateAxes({nnx.Intermediate: 1, ...: nnx.Carry})
        backprop_steps = self._normalize_backprop_steps(backprop_steps, koopman_steps, repeat_steps)
        repeat_indices = jnp.arange(repeat_steps)
        latent_0 = self.encode(u)

        _, u_traj = nnx.scan(
            partial(
                GUKNO._latent_scan_step,
                koopman_steps=koopman_steps,
                sow=sow,
                dt=dt,
                backprop_steps=backprop_steps,
            ),
            in_axes=(state_axes, nnx.Carry, 0),
            out_axes=(nnx.Carry, 1),
            length=repeat_steps,
        )(self, latent_0, repeat_indices)

        if sow:
            intermediates = nnx.pure(nnx.pop(self, nnx.Intermediate))
            self.sow(nnx.Intermediate, "u_koopman", intermediates.u_koopman, reduce_fn=lambda xs, x: x)

        u_traj = self.latent_state.flatten_rollout(u_traj)
        return self.decode(u_traj, resolution=self._resolution_from_state(u))

    def step(self, u_0, sow=True, koopman_steps=4, dt=1.0):
        time = jnp.linspace(dt, dt * koopman_steps, koopman_steps)
        encoded = self.encode(u_0)
        u_koopman = self.evolve_latent(encoded, time)
        u_decoded = self.decode(u_koopman, resolution=self._resolution_from_state(u_0))

        if sow:
            self.sow(
                nnx.Intermediate,
                "u_koopman",
                u_koopman,
                reduce_fn=lambda xs, x: x,
            )
        return u_decoded

    def _scan_step(self, u_0, repeat_index, *, sow, koopman_steps, dt, backprop_steps):
        start_step = repeat_index * koopman_steps
        should_stop_gradient = False
        if backprop_steps is not None:
            should_stop_gradient = (start_step > 0) & (start_step % backprop_steps == 0)
        u_0 = jax.lax.select(should_stop_gradient, jax.lax.stop_gradient(u_0), u_0)
        u_traj = self.step(u_0, sow=sow, koopman_steps=koopman_steps, dt=dt)
        return u_traj[:, -1], u_traj

    def _normalize_backprop_steps(self, backprop_steps, koopman_steps, repeat_steps):
        num_steps = koopman_steps * repeat_steps
        if backprop_steps is None or backprop_steps >= num_steps or backprop_steps == -1:
            return None
        if backprop_steps <= 0:
            raise ValueError("backprop_steps must be a positive integer, None, -1, or >= total steps.")
        if backprop_steps % koopman_steps != 0:
            raise ValueError(
                "parallel Koopman evolution can only truncate at repeat boundaries; "
                "backprop_steps must be a multiple of koopman_steps."
            )
        return backprop_steps

    @partial(
        nnx.jit,
        static_argnames=[
            "koopman_steps",
            "repeat_steps",
            "backprop_steps",
            "sow",
            "dt",
            "rollout_type",
        ],
    )
    def __call__(
        self,
        u,
        koopman_steps=8,
        repeat_steps=1,
        backprop_steps=None,
        sow=False,
        dt=None,
        rollout_type=None,
    ):
        dt = self.dt if dt is None else dt
        rollout_type = self.rollout_type if rollout_type is None else rollout_type

        if rollout_type == "no_rollout":
            koopman_steps = koopman_steps * repeat_steps
            repeat_steps = 1

        if rollout_type == "latent":
            return self._latent_rollout(u, koopman_steps, repeat_steps, backprop_steps, sow, dt)

        state_axes = nnx.StateAxes({nnx.Intermediate: 1, ...: nnx.Carry})
        backprop_steps = self._normalize_backprop_steps(backprop_steps, koopman_steps, repeat_steps)
        repeat_indices = jnp.arange(repeat_steps)

        _, u_traj = nnx.scan(
            partial(
                GUKNO._scan_step,
                koopman_steps=koopman_steps,
                sow=sow,
                dt=dt,
                backprop_steps=backprop_steps,
            ),
            in_axes=(state_axes, nnx.Carry, 0),
            out_axes=(nnx.Carry, 1),
            length=repeat_steps,
        )(self, u, repeat_indices)

        if sow:
            intermediates = nnx.pure(nnx.pop(self, nnx.Intermediate))
            self.sow(nnx.Intermediate, "u_koopman", intermediates.u_koopman, reduce_fn=lambda xs, x: x)

        return u_traj.reshape(u_traj.shape[0], -1, *u_traj.shape[3:])

    def inference(self, u_0, t, dt_koop=None, interpolation_method="akima", rollout_type=None):
        return run_inference(
            self,
            u_0,
            t,
            dt_koop=dt_koop,
            interpolation_method=interpolation_method,
            rollout_type=rollout_type,
        )
