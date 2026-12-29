from __future__ import annotations

from functools import partial
import math

from flax import nnx
import jax
import jax.numpy as jnp

from gukno.networks.autoencoders.fno_autoencoder import FNOAutoencoder
from gukno.networks.autoencoders.glow import GlowAutoencoder
from gukno.networks.inference import (
    discrete_equidistant_interpolated,
    inference as run_inference,
)
from gukno.networks.latent_evolution_networks import (
    KOOPMAN_MATRIX_TYPES,
    FunctionLatentEvolutionNetwork,
    aggregate_latent,
)
from gukno.utils.kernel_inits import get_kernel_init


default_kernel_init = get_kernel_init("orthogonal")

# "glow" is exactly invertible on its image, D(E(u)) = u. "fno" is a pair of FNOs
# trained with a reconstruction loss (see gukno.loss_fns.reconstruction).
AUTOENCODER_TYPES = {"glow", "fno"}


def _sample_squared_norm(tree):
    """Return one squared Euclidean norm per batch element for a pytree."""
    leaves = jax.tree.leaves(tree)
    if not leaves:
        raise ValueError("Expected at least one array leaf.")
    energies = [
        jnp.sum(jnp.abs(leaf) ** 2, axis=tuple(range(1, leaf.ndim)))
        for leaf in leaves
    ]
    return sum(energies[1:], start=energies[0])


def _relative_sample_error(candidate, reference):
    """Return a scale-normalized L2 discrepancy for every batch element."""
    difference = jax.tree.map(lambda x, y: x - y, candidate, reference)
    numerator = _sample_squared_norm(difference)
    denominator = _sample_squared_norm(reference)
    eps = jnp.finfo(denominator.dtype).eps
    return jnp.sqrt(numerator / jnp.maximum(denominator, eps))


class GUKNO(nnx.Module):
    """G-unitary Koopman neural operator.

    An autoencoder maps the PDE state to a latent field, and one G-unitary
    Koopman matrix evolves that field pointwise in space. ``autoencoder_type``
    selects the invertible Glow encoder (the default) or a pair of FNOs.
    ``latent_state`` is the stored name of the evolution network, so saved
    weights keep their parameter names.
    """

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
        eigval_num_layers=2,
        eigval_refresh_mode="trajectory",
        eigval_context_mode="invariants",
        eigval_w0=30.0,
        eigval_w0_initial=30.0,
        gram_identity_init=True,
        gram_trainable=True,
        gram_dense_parameterization=True,
        gram_determinant_normalize=False,
        gram_spectral_normalize=False,
        gram_spectral_condition_max=0.0,
        stiefel_dense_parameterization=True,
        dt=1.0,
        dt_koop=jnp.inf,
        rollout_type="physical",
        autoencoder_type="glow",
        norm=None,
        *,
        rngs,
    ):
        del norm
        if rollout_type not in {"physical", "latent", "no_rollout"}:
            raise ValueError(
                f"Unknown rollout_type '{rollout_type}'. Expected 'physical', 'latent', or 'no_rollout'."
            )
        if eigval_refresh_mode not in {"rollout", "trajectory"}:
            raise ValueError(
                "eigval_refresh_mode must be 'rollout' or 'trajectory'. "
                "Use rollout_type='latent' and koopman_steps=n for an n-step "
                "latent refresh interval."
            )
        if eigval_context_mode not in {
            "full", "inactive", "invariants", "action_invariants"
        }:
            raise ValueError(
                "eigval_context_mode must be 'full', 'inactive', "
                "'invariants', or 'action_invariants'."
            )
        if autoencoder_type not in AUTOENCODER_TYPES:
            supported = ", ".join(sorted(AUTOENCODER_TYPES))
            raise ValueError(f"autoencoder_type must be one of: {supported}.")
        if koopman_matrix not in KOOPMAN_MATRIX_TYPES:
            supported = ", ".join(sorted(KOOPMAN_MATRIX_TYPES))
            raise ValueError(f"koopman_matrix must be one of: {supported}.")

        self.rollout_type = rollout_type
        self.eigval_refresh_mode = eigval_refresh_mode
        self.eigval_context_mode = eigval_context_mode
        self.autoencoder_type = autoencoder_type

        encoder_args = {} if encoder_args is None else encoder_args
        decoder_args = {} if decoder_args is None else decoder_args
        autoencoder_args = {} if autoencoder_args is None else dict(autoencoder_args)

        complex_observables = "unitary" in koopman_matrix or "complex" in koopman_matrix
        complex_weights = complex_observables
        if convert_complex_to_real and not complex_valued:
            raise ValueError(
                "convert_complex_to_real=True requires a complex-valued physical PDE."
            )
        if convert_complex_to_real and complex_observables:
            raise ValueError(
                "Complex PDEs converted to real channels require an orthogonal real Koopman operator."
            )
        if complex_valued and not convert_complex_to_real and not complex_observables:
            raise ValueError(
                "Native complex PDEs require a unitary complex Koopman operator. "
                "Use convert_complex_to_real=True with an orthogonal operator for a real model."
            )

        if autoencoder_type == "glow":
            glow_args = autoencoder_args | {
                "stiefel_method": stiefel_method,
                "stiefel_dense_parameterization": stiefel_dense_parameterization,
            }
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
                **glow_args,
                rngs=rngs,
            )
        else:
            self.autoencoder = FNOAutoencoder(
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
            "eigval_num_layers": eigval_num_layers,
            "eigval_w0": eigval_w0,
            "eigval_w0_initial": eigval_w0_initial,
            "eigval_context_mode": eigval_context_mode,
            "gram_identity_init": gram_identity_init,
            "gram_trainable": gram_trainable,
            "gram_dense_parameterization": gram_dense_parameterization,
            "gram_determinant_normalize": gram_determinant_normalize,
            "gram_spectral_normalize": gram_spectral_normalize,
            "gram_spectral_condition_max": gram_spectral_condition_max,
            "stiefel_dense_parameterization": stiefel_dense_parameterization,
            "spatial_dims": spatial_dims,
        }
        self.latent_state = FunctionLatentEvolutionNetwork(
            koopman_dim,
            aggregation_fn=lambda latent: aggregate_latent(self.autoencoder, latent),
            koopman_kwargs=koopman_kwargs,
        )
        self.koopman = self.latent_evolution_network.primary_koopman

        self.spatial_dims = spatial_dims
        self.spatial_axes = tuple(range(-2, -self.spatial_dims - 2, -1))
        self.dt = dt
        self.dt_koop = dt_koop

    @property
    def latent_evolution_network(self):
        """The latent-evolution Adapter used between encoding and decoding."""
        return self.latent_state

    def encode(self, u, **kwargs):
        if hasattr(self.autoencoder, "encode"):
            import inspect
            sig = inspect.signature(self.autoencoder.encode)
            valid_kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
            return self.autoencoder.encode(u, **valid_kwargs)
        return self.autoencoder(u)

    def encode_and_ldj(self, u, ldj=0.0, **kwargs):
        if not hasattr(self.autoencoder, "encode_and_ldj"):
            raise ValueError("This autoencoder Adapter does not expose log-determinant Jacobians.")
        import inspect
        sig = inspect.signature(self.autoencoder.encode_and_ldj)
        valid_kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
        return self.autoencoder.encode_and_ldj(u, ldj, **valid_kwargs)

    def decode(self, latent, resolution=None):
        return self.latent_evolution_network.decode(
            self.autoencoder,
            latent,
            resolution=resolution,
        )

    def spectral_context(self, encoded):
        return self.latent_evolution_network.spectral_context(encoded)

    def inactive_coordinates(self, encoded):
        """Return the factorization's structural zero-generator coordinates."""
        if not hasattr(self.koopman, "inactive_coordinates"):
            raise ValueError(
                "Inactive coordinates require a rank-factorized Koopman matrix."
            )
        return self.koopman.inactive_coordinates(encoded)

    def invariant_context(self, encoded):
        """Return inactive coordinates and invariant active modal powers."""
        if not hasattr(self.koopman, "invariant_context"):
            raise ValueError(
                "Invariant context requires a rank-factorized Koopman matrix."
            )
        return self.koopman.invariant_context(encoded)

    def active_actions(self, encoded):
        """Return the latent phase/rotation action variables."""
        if not hasattr(self.koopman, "active_actions"):
            raise ValueError(
                "Active actions require a rank-factorized Koopman matrix."
            )
        return self.koopman.active_actions(encoded)

    def evolve_latent(self, encoded, t, spectral_context=None):
        return self.latent_evolution_network.evolve(
            encoded,
            t,
            spectral_context=spectral_context,
        )

    def koopman_loss_target(self, encoded):
        return self.latent_evolution_network.koopman_loss_target(
            self.autoencoder,
            encoded,
        )

    def autoencode(self, u, **kwargs):
        if hasattr(self.autoencoder, "__call__"):
            import inspect
            sig = inspect.signature(self.autoencoder.__call__)
            valid_kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
            return self.autoencoder(u, **valid_kwargs)
        return self.autoencoder(u)

    def nll(self, z, ldj):
        if not hasattr(self.autoencoder, "nll"):
            raise ValueError("This autoencoder Adapter does not expose negative log-likelihood.")
        return self.autoencoder.nll(z, ldj)

    def _resolution_from_state(self, u):
        return u.shape[-self.spatial_dims - 1 : -1]

    def _latent_scan_step(self, carry, repeat_index, *, koopman_steps, dt, backprop_steps):
        if self.eigval_refresh_mode == "trajectory":
            latent_0, spectral_context = carry
        else:
            latent_0 = carry
            spectral_context = None
        start_step = repeat_index * koopman_steps
        should_stop_gradient = False
        if backprop_steps is not None:
            should_stop_gradient = (start_step > 0) & (start_step % backprop_steps == 0)
        latent_0 = self.latent_evolution_network.stop_gradient(
            latent_0,
            should_stop_gradient,
        )

        time = jnp.linspace(dt, dt * koopman_steps, koopman_steps)
        u_koopman = self.evolve_latent(
            latent_0,
            time,
            spectral_context=spectral_context,
        )
        next_latent = self.latent_evolution_network.last_step(u_koopman)
        next_carry = (
            (next_latent, spectral_context)
            if self.eigval_refresh_mode == "trajectory"
            else next_latent
        )
        return next_carry, u_koopman

    def _latent_rollout_outputs(
        self,
        u,
        koopman_steps,
        repeat_steps,
        backprop_steps,
        dt,
        **kwargs,
    ):
        state_axes = nnx.StateAxes({...: nnx.Carry})
        backprop_steps = self._normalize_backprop_steps(backprop_steps, koopman_steps, repeat_steps)
        repeat_indices = jnp.arange(repeat_steps)
        latent_0 = self.encode(u, **kwargs)
        carry = (
            (latent_0, self.spectral_context(latent_0))
            if self.eigval_refresh_mode == "trajectory"
            else latent_0
        )

        _, u_traj = nnx.scan(
            partial(
                GUKNO._latent_scan_step,
                koopman_steps=koopman_steps,
                dt=dt,
                backprop_steps=backprop_steps,
            ),
            in_axes=(state_axes, nnx.Carry, 0),
            out_axes=(nnx.Carry, 1),
            length=repeat_steps,
        )(self, carry, repeat_indices)

        u_koopman = self.latent_evolution_network.flatten_rollout(u_traj)
        u_decoded = self.decode(
            u_koopman,
            resolution=self._resolution_from_state(u),
        )
        return u_decoded, u_traj

    def _step_outputs(
        self,
        u_0,
        koopman_steps=4,
        dt=1.0,
        spectral_context=None,
        **kwargs,
    ):
        time = jnp.linspace(dt, dt * koopman_steps, koopman_steps)
        encoded = self.encode(u_0, **kwargs)
        u_koopman = self.evolve_latent(
            encoded,
            time,
            spectral_context=spectral_context,
        )
        u_decoded = self.decode(
            u_koopman,
            resolution=self._resolution_from_state(u_0),
        )
        return u_decoded, u_koopman

    def step(
        self,
        u_0,
        sow=True,
        koopman_steps=4,
        dt=1.0,
        spectral_context=None,
        **kwargs,
    ):
        u_decoded, u_koopman = self._step_outputs(
            u_0,
            koopman_steps=koopman_steps,
            dt=dt,
            spectral_context=spectral_context,
            **kwargs,
        )

        if sow:
            # Capture once after scan: capture state is not a scan carry, so
            # sowing inside the body cannot reliably assemble rollout blocks.
            self.sow(
                nnx.Intermediate,
                "u_koopman",
                u_koopman,
                reduce_fn=lambda xs, x: x,
            )
        return u_decoded

    def _scan_step(
        self,
        carry,
        repeat_index,
        *,
        return_latent,
        koopman_steps,
        dt,
        backprop_steps,
        **kwargs,
    ):
        if self.eigval_refresh_mode == "trajectory":
            u_0, spectral_context = carry
        else:
            u_0 = carry
            spectral_context = None
        start_step = repeat_index * koopman_steps
        should_stop_gradient = False
        if backprop_steps is not None:
            should_stop_gradient = (start_step > 0) & (start_step % backprop_steps == 0)
        u_0 = jax.lax.select(should_stop_gradient, jax.lax.stop_gradient(u_0), u_0)
        u_traj, u_koopman = self._step_outputs(
            u_0,
            koopman_steps=koopman_steps,
            dt=dt,
            spectral_context=spectral_context,
            **kwargs,
        )
        next_u = u_traj[:, -1]
        next_carry = (
            (next_u, spectral_context)
            if self.eigval_refresh_mode == "trajectory"
            else next_u
        )
        outputs = (u_traj, u_koopman) if return_latent else u_traj
        return next_carry, outputs

    def _latent_gram_energy(self, latent):
        """Return the per-sample latent energy induced by the learned Gram."""
        gram_factor = getattr(self.koopman, "R", None)
        whitened = latent if gram_factor is None else gram_factor.encode(latent)
        return _sample_squared_norm(whitened)

    def _boundary_metric_scan_step(
        self,
        carry,
        _scan_input,
        *,
        koopman_steps,
        dt,
        resolution,
        **kwargs,
    ):
        """Advance one physical block and measure its terminal projection."""
        if self.eigval_refresh_mode == "trajectory":
            u_start, frozen_context = carry
        else:
            u_start = carry
            frozen_context = None

        latent_start = self.encode(u_start, **kwargs)
        current_context = self.spectral_context(latent_start)
        evolution_context = (
            frozen_context
            if self.eigval_refresh_mode == "trajectory"
            else current_context
        )
        time = jnp.linspace(dt, dt * koopman_steps, koopman_steps)
        latent_sequence = self.evolve_latent(
            latent_start,
            time,
            spectral_context=evolution_context,
        )
        latent_before = self.latent_evolution_network.last_step(latent_sequence)
        u_boundary = self.decode(latent_before, resolution=resolution)
        latent_after = self.encode(u_boundary, **kwargs)
        reconstructed_boundary = self.decode(latent_after, resolution=resolution)
        boundary_context = self.spectral_context(latent_before)
        next_context = self.spectral_context(latent_after)

        energy_before = self._latent_gram_energy(latent_before)
        energy_after = self._latent_gram_energy(latent_after)
        energy_eps = jnp.finfo(energy_before.dtype).eps
        gram_energy_jump = jnp.abs(energy_after - energy_before) / jnp.maximum(
            energy_before,
            energy_eps,
        )
        if boundary_context is None or next_context is None:
            counterfactual_frequency_jump = jnp.zeros_like(gram_energy_jump)
        else:
            counterfactual_frequency_jump = _relative_sample_error(
                next_context,
                boundary_context,
            )

        metrics = {
            "latent_closure_relative_l2": _relative_sample_error(
                latent_after,
                latent_before,
            ),
            "gram_energy_relative_jump": gram_energy_jump,
            # Even when frequencies are operationally frozen for the whole
            # trajectory, this asks how much a hypothetical refresh would
            # change solely because of the decode/re-encode projection.
            "counterfactual_eig_frequency_relative_jump": (
                counterfactual_frequency_jump
            ),
            "physical_reconstruction_relative_l2": _relative_sample_error(
                reconstructed_boundary,
                u_boundary,
            ),
        }
        next_carry = (
            (u_boundary, frozen_context)
            if self.eigval_refresh_mode == "trajectory"
            else u_boundary
        )
        return next_carry, metrics

    @partial(
        nnx.jit,
        static_argnames=["koopman_steps", "repeat_steps", "dt"],
    )
    def rollout_boundary_metrics(
        self,
        u,
        *,
        koopman_steps: int,
        repeat_steps: int,
        dt: float | None = None,
        **kwargs,
    ):
        """Measure decode/re-encode discontinuities in a physical rollout.

        The returned arrays have shape ``(batch, repeat_steps - 1)``. The
        terminal block is deliberately omitted because its decoded endpoint
        is returned to the caller and is not re-encoded for another block.
        ``latent_closure_relative_l2`` measures ``E(D(z^-)) - z^-``;
        ``gram_energy_relative_jump`` measures its induced G-energy change;
        ``counterfactual_eig_frequency_relative_jump`` compares the
        conditional frequencies immediately before and after projection (it
        remains counterfactual when the operational frequency is frozen); and
        ``physical_reconstruction_relative_l2`` measures
        ``D(E(u^-)) - u^-``. This method is diagnostic-only and does not
        participate in the loss.
        """
        if koopman_steps <= 0 or repeat_steps <= 0:
            raise ValueError("koopman_steps and repeat_steps must be positive.")
        dt = self.dt if dt is None else dt
        resolution = self._resolution_from_state(u)
        carry = u
        if self.eigval_refresh_mode == "trajectory":
            latent_initial = self.encode(u, **kwargs)
            carry = (u, self.spectral_context(latent_initial))

        state_axes = nnx.StateAxes({...: nnx.Carry})
        _, metrics = nnx.scan(
            partial(
                GUKNO._boundary_metric_scan_step,
                koopman_steps=koopman_steps,
                dt=dt,
                resolution=resolution,
                **kwargs,
            ),
            in_axes=(state_axes, nnx.Carry, None),
            out_axes=(nnx.Carry, 1),
            length=repeat_steps,
        )(self, carry, None)
        return jax.tree.map(lambda values: values[:, :-1], metrics)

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

    def _normalize_scheduled_backprop_steps(
        self,
        backprop_steps,
        rollout_schedule,
    ):
        num_steps = sum(rollout_schedule)
        if backprop_steps is None or backprop_steps >= num_steps or backprop_steps == -1:
            return None
        if backprop_steps <= 0:
            raise ValueError(
                "backprop_steps must be a positive integer, None, -1, "
                "or >= total steps."
            )

        block_boundaries = set()
        elapsed_steps = 0
        for block_steps in rollout_schedule[:-1]:
            elapsed_steps += block_steps
            block_boundaries.add(elapsed_steps)
        truncation_boundaries = set(range(backprop_steps, num_steps, backprop_steps))
        missing_boundaries = sorted(truncation_boundaries - block_boundaries)
        if missing_boundaries:
            raise ValueError(
                "Variable-block Koopman evolution can only truncate at rollout "
                f"boundaries; missing boundaries at steps {missing_boundaries}."
            )
        return backprop_steps

    def _scheduled_physical_rollout_outputs(
        self,
        u,
        rollout_schedule,
        backprop_steps,
        truncate_rollout_boundaries,
        dt,
        remat_blocks=False,
        **kwargs,
    ):
        if not rollout_schedule:
            raise ValueError("rollout_schedule must contain at least one block.")
        if any(block_steps <= 0 for block_steps in rollout_schedule):
            raise ValueError("Every rollout block length must be positive.")

        if truncate_rollout_boundaries:
            backprop_steps = None
        else:
            backprop_steps = self._normalize_scheduled_backprop_steps(
                backprop_steps,
                rollout_schedule,
            )
        spectral_context = None
        if self.eigval_refresh_mode == "trajectory":
            encoded_0 = self.encode(u, **kwargs)
            spectral_context = self.spectral_context(encoded_0)

        u_0 = u
        elapsed_steps = 0
        physical_blocks = []
        latent_blocks = []
        for block_steps in rollout_schedule:
            if (
                elapsed_steps > 0
                and (
                    truncate_rollout_boundaries
                    or (
                        backprop_steps is not None
                        and elapsed_steps % backprop_steps == 0
                    )
                )
            ):
                u_0 = jax.lax.stop_gradient(u_0)
            if remat_blocks:
                def block_outputs(model, u_start, context):
                    return model._step_outputs(
                        u_start,
                        koopman_steps=block_steps,
                        dt=dt,
                        spectral_context=context,
                        **kwargs,
                    )

                u_block, latent_block = nnx.remat(block_outputs)(
                    self, u_0, spectral_context
                )
            else:
                u_block, latent_block = self._step_outputs(
                    u_0,
                    koopman_steps=block_steps,
                    dt=dt,
                    spectral_context=spectral_context,
                    **kwargs,
                )
            physical_blocks.append(u_block)
            latent_blocks.append(latent_block)
            u_0 = u_block[:, -1]
            elapsed_steps += block_steps

        u_pred = jnp.concatenate(physical_blocks, axis=1)
        u_koopman = jax.tree.map(
            lambda *blocks: jnp.concatenate(blocks, axis=1),
            *latent_blocks,
        )
        return u_pred, u_koopman

    def _masked_rollout_scan_step(
        self,
        carry,
        cut_after_step,
        *,
        truncate_rollout_boundaries,
        dt,
        resolution,
        **kwargs,
    ):
        if self.eigval_refresh_mode == "trajectory":
            latent_start, spectral_context, block_age = carry
        else:
            latent_start, block_age = carry
            spectral_context = None

        time = jnp.reshape((block_age + 1) * dt, (1,))
        latent_sequence = self.evolve_latent(
            latent_start,
            time,
            spectral_context=spectral_context,
        )
        latent_prediction = self.latent_evolution_network.last_step(
            latent_sequence
        )
        u_prediction = self.decode(
            latent_prediction,
            resolution=resolution,
        )

        reencode_input = (
            jax.lax.stop_gradient(u_prediction)
            if truncate_rollout_boundaries
            else u_prediction
        )
        reencoded = self.encode(reencode_input, **kwargs)
        next_latent_start = jax.tree.map(
            lambda candidate, current: jnp.where(
                cut_after_step,
                candidate,
                current,
            ),
            reencoded,
            latent_start,
        )
        next_block_age = jnp.where(
            cut_after_step,
            jnp.asarray(0, dtype=block_age.dtype),
            block_age + 1,
        )
        next_carry = (
            (next_latent_start, spectral_context, next_block_age)
            if self.eigval_refresh_mode == "trajectory"
            else (next_latent_start, next_block_age)
        )
        return next_carry, (u_prediction, latent_prediction)

    def _masked_physical_rollout_outputs(
        self,
        u,
        cut_after_steps,
        truncate_rollout_boundaries,
        dt,
        **kwargs,
    ):
        if cut_after_steps.ndim != 1 or cut_after_steps.shape[0] <= 0:
            raise ValueError(
                "cut_after_steps must be a non-empty rank-one boolean array."
            )
        cut_after_steps = cut_after_steps.astype(jnp.bool_)
        cut_after_steps = cut_after_steps.at[-1].set(False)
        resolution = self._resolution_from_state(u)
        latent_0 = self.encode(u, **kwargs)
        block_age = jnp.asarray(0, dtype=jnp.int32)
        carry = (
            (latent_0, self.spectral_context(latent_0), block_age)
            if self.eigval_refresh_mode == "trajectory"
            else (latent_0, block_age)
        )
        state_axes = nnx.StateAxes({...: nnx.Carry})
        _, outputs = nnx.scan(
            partial(
                GUKNO._masked_rollout_scan_step,
                truncate_rollout_boundaries=truncate_rollout_boundaries,
                dt=dt,
                resolution=resolution,
                **kwargs,
            ),
            in_axes=(state_axes, nnx.Carry, 0),
            out_axes=(nnx.Carry, 1),
            length=cut_after_steps.shape[0],
        )(self, carry, cut_after_steps)
        return outputs

    def _rollout(
        self,
        u,
        koopman_steps,
        repeat_steps,
        backprop_steps,
        sow,
        return_latent,
        dt,
        rollout_type,
        rollout_schedule,
        truncate_rollout_boundaries,
        **kwargs,
    ):
        remat_blocks = bool(kwargs.pop("remat_blocks", False))
        if remat_blocks and rollout_schedule is None:
            raise ValueError("remat_blocks requires a rollout_schedule.")
        if rollout_schedule is not None:
            rollout_schedule = tuple(int(block) for block in rollout_schedule)
            if rollout_type != "physical":
                raise ValueError(
                    "Variable rollout schedules currently require "
                    "rollout_type='physical'."
                )
            if sow:
                raise ValueError(
                    "Variable rollout schedules return latent predictions "
                    "directly; use rollout_with_latent instead of sow=True."
                )
            u_pred, u_koopman = self._scheduled_physical_rollout_outputs(
                u,
                rollout_schedule,
                backprop_steps,
                truncate_rollout_boundaries,
                dt,
                remat_blocks=remat_blocks,
                **kwargs,
            )
            if return_latent:
                return u_pred, u_koopman
            return u_pred

        if rollout_type == "no_rollout":
            koopman_steps = koopman_steps * repeat_steps
            repeat_steps = 1

        if rollout_type == "latent":
            u_pred, u_koopman_blocks = self._latent_rollout_outputs(
                u,
                koopman_steps,
                repeat_steps,
                backprop_steps,
                dt,
                **kwargs,
            )
        else:
            state_axes = nnx.StateAxes({...: nnx.Carry})
            backprop_steps = self._normalize_backprop_steps(
                backprop_steps,
                koopman_steps,
                repeat_steps,
            )
            repeat_indices = jnp.arange(repeat_steps)
            carry = u
            if self.eigval_refresh_mode == "trajectory":
                encoded_0 = self.encode(u, **kwargs)
                carry = (u, self.spectral_context(encoded_0))

            needs_latent = sow or return_latent
            _, scan_outputs = nnx.scan(
                partial(
                    GUKNO._scan_step,
                    return_latent=needs_latent,
                    koopman_steps=koopman_steps,
                    dt=dt,
                    backprop_steps=backprop_steps,
                    **kwargs,
                ),
                in_axes=(state_axes, nnx.Carry, 0),
                out_axes=(nnx.Carry, 1),
                length=repeat_steps,
            )(self, carry, repeat_indices)

            if needs_latent:
                u_traj, u_koopman_blocks = scan_outputs
            else:
                u_traj = scan_outputs
                u_koopman_blocks = None
            u_pred = u_traj.reshape(u_traj.shape[0], -1, *u_traj.shape[3:])

        if sow:
            self.sow(
                nnx.Intermediate,
                "u_koopman",
                u_koopman_blocks,
                reduce_fn=lambda _previous, current: current,
            )

        if return_latent:
            return u_pred, self.latent_evolution_network.flatten_rollout(
                u_koopman_blocks
            )
        return u_pred

    @partial(
        nnx.jit,
        static_argnames=[
            "koopman_steps",
            "repeat_steps",
            "backprop_steps",
            "sow",
            "dt",
            "rollout_type",
            "rollout_schedule",
            "truncate_rollout_boundaries",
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
        rollout_schedule=None,
        truncate_rollout_boundaries=False,
        **kwargs,
    ):
        dt = self.dt if dt is None else dt
        rollout_type = self.rollout_type if rollout_type is None else rollout_type

        return self._rollout(
            u,
            koopman_steps,
            repeat_steps,
            backprop_steps,
            sow,
            False,
            dt,
            rollout_type,
            rollout_schedule,
            truncate_rollout_boundaries,
            **kwargs,
        )

    @partial(
        nnx.jit,
        static_argnames=[
            "koopman_steps",
            "repeat_steps",
            "backprop_steps",
            "dt",
            "rollout_type",
            "rollout_schedule",
            "truncate_rollout_boundaries",
            "remat_blocks",
        ],
    )
    def rollout_with_latent(
        self,
        u,
        koopman_steps=8,
        repeat_steps=1,
        backprop_steps=None,
        dt=None,
        rollout_type=None,
        rollout_schedule=None,
        truncate_rollout_boundaries=False,
        remat_blocks=False,
        **kwargs,
    ):
        """Return physical and flattened latent predictions without Intermediate state.

        ``rollout_schedule`` is an optional tuple of physical-rollout block
        lengths. A schedule ``(2, 1)`` evolves from the initial encoding at
        ``dt`` and ``2*dt``, decodes and re-encodes the second prediction, then
        evolves that new latent state for one further ``dt``. When supplied,
        the schedule defines the total horizon and the fixed
        ``koopman_steps``/``repeat_steps`` block structure is ignored.

        ``remat_blocks`` recomputes each scheduled block's activations in the
        backward pass instead of storing them. The result and its gradients are
        unchanged; memory then grows with the number of blocks only through the
        block boundaries (ZK at horizon 32 needs it on a 32 GB GPU).
        """
        dt = self.dt if dt is None else dt
        rollout_type = self.rollout_type if rollout_type is None else rollout_type
        if remat_blocks:
            kwargs["remat_blocks"] = True
        return self._rollout(
            u,
            koopman_steps,
            repeat_steps,
            backprop_steps,
            False,
            True,
            dt,
            rollout_type,
            rollout_schedule,
            truncate_rollout_boundaries,
            **kwargs,
        )

    @partial(
        nnx.jit,
        static_argnames=[
            "truncate_rollout_boundaries",
            "dt",
        ],
    )
    def rollout_with_cut_mask(
        self,
        u,
        cut_after_steps,
        *,
        truncate_rollout_boundaries=False,
        dt=None,
        **kwargs,
    ):
        """Roll out one dynamically sampled decode/re-encode composition.

        ``cut_after_steps[i]`` selects whether prediction ``i`` is decoded and
        re-encoded before the following latent step. The final entry is ignored.
        """
        dt = self.dt if dt is None else dt
        return self._masked_physical_rollout_outputs(
            u,
            cut_after_steps,
            truncate_rollout_boundaries,
            dt,
            **kwargs,
        )

    def inference(self, u_0, t, dt_koop=None, interpolation_method="linear", rollout_type=None):
        return run_inference(
            self,
            u_0,
            t,
            dt_koop=dt_koop,
            interpolation_method=interpolation_method,
            rollout_type=rollout_type,
        )

    def rollout_equidistant(
        self,
        u_0,
        *,
        num_steps: int,
        dt: float,
        dt_koop: float | None = None,
        rollout_type: str | None = None,
    ):
        """Fast equidistant inference without inspecting device time arrays.

        This is the scalar-plan equivalent of ``inference(u_0, t)`` for a
        regular grid. It avoids device-to-host checks when an evaluator already
        knows the grid spacing and rollout policy.
        """
        num_steps = int(num_steps)
        dt = float(dt)
        if num_steps <= 0:
            raise ValueError("num_steps must be positive.")
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be positive and finite.")

        rollout_type = self.rollout_type if rollout_type is None else rollout_type
        if rollout_type not in {"physical", "latent", "no_rollout"}:
            raise ValueError(
                "rollout_type must be 'physical', 'latent', or 'no_rollout'."
            )

        if self.latent_evolution_network.is_discrete:
            return discrete_equidistant_interpolated(
                self,
                u_0,
                num_steps=num_steps,
                dt=dt,
                dt_koop=dt_koop,
                rollout_type=rollout_type,
            )

        if rollout_type == "no_rollout":
            koopman_steps = num_steps
            repeat_steps = 1
        else:
            dt_koop = self.dt_koop if dt_koop is None else float(dt_koop)
            if not math.isfinite(dt_koop) or dt_koop <= 0.0:
                raise ValueError(
                    "Finite positive dt_koop is required for a rolled-out path."
                )
            ratio = dt_koop / dt
            koopman_steps = int(round(ratio))
            if koopman_steps <= 0 or abs(ratio - koopman_steps) > 1e-5:
                raise ValueError(
                    "dt_koop must be a positive integer multiple of dt for "
                    "equidistant rollout."
                )
            repeat_steps = (
                num_steps + koopman_steps - 1
            ) // koopman_steps

        prediction = self(
            u_0,
            koopman_steps=koopman_steps,
            repeat_steps=repeat_steps,
            backprop_steps=None,
            sow=False,
            dt=dt,
            rollout_type=rollout_type,
        )
        return prediction[:, :num_steps]
