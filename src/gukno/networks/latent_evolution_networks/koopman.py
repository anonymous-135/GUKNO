from __future__ import annotations

from flax import nnx
import jax
import jax.numpy as jnp

from gukno.matrices.orthogonal_decomposition import OrthogonalDecompositionMatrix
from gukno.matrices.stiefel import StiefelMatrix
from gukno.matrices.unitary_decomposition import UnitaryDecompositionMatrix


KOOPMAN_MATRIX_TYPES = {
    "unitary_factorized",
    "orthogonal_factorized",
    "unitary",
    "orthogonal",
    "unconstrained_complex",
    "unconstrained_real",
}


def _rank_dim(dim: int, rank: float) -> int:
    return min(dim, max(1, int(rank * dim)))


def make_koopman_matrix(
    dim: int,
    *,
    koopman_matrix: str,
    rank: float,
    dropout: float,
    complex_weights: bool,
    complex_input: bool,
    rngs: nnx.Rngs,
    method: str,
    gram_matrix: bool,
    kernel_init,
    eigval_network: bool,
    spatial_dims: int,
    eigval_network_type: str = "mlp",
    eigval_num_layers: int = 2,
    eigval_w0: float = 30.0,
    eigval_w0_initial: float = 30.0,
    eigval_context_mode: str = "full",
    gram_identity_init: bool = True,
    gram_trainable: bool = True,
    gram_dense_parameterization: bool = True,
    gram_determinant_normalize: bool = False,
    gram_spectral_normalize: bool = False,
    gram_spectral_condition_max: float = 0.0,
    stiefel_dense_parameterization: bool = True,
    aggregation_fn=nnx.identity,
):
    if koopman_matrix == "unitary_factorized":
        return UnitaryDecompositionMatrix(
            dim,
            _rank_dim(dim, rank),
            dropout=dropout,
            complex_weights=True,
            complex_input=complex_input,
            rngs=rngs,
            method=method,
            gram_matrix=gram_matrix,
            kernel_init=kernel_init,
            eigval_network=eigval_network,
            eigval_network_type=eigval_network_type,
            num_layers=eigval_num_layers,
            eigval_w0=eigval_w0,
            eigval_w0_initial=eigval_w0_initial,
            eigval_context_mode=eigval_context_mode,
            gram_identity_init=gram_identity_init,
            gram_trainable=gram_trainable,
            gram_dense_parameterization=gram_dense_parameterization,
            gram_determinant_normalize=gram_determinant_normalize,
            gram_spectral_normalize=gram_spectral_normalize,
            gram_spectral_condition_max=gram_spectral_condition_max,
            stiefel_dense_parameterization=stiefel_dense_parameterization,
            spatial_dims=spatial_dims,
            aggregation_fn=aggregation_fn,
        )

    if koopman_matrix == "orthogonal_factorized":
        return OrthogonalDecompositionMatrix(
            dim,
            _rank_dim(dim, rank),
            dropout=dropout,
            complex_weights=complex_weights,
            complex_input=complex_input,
            rngs=rngs,
            method=method,
            gram_matrix=gram_matrix,
            kernel_init=kernel_init,
            eigval_network=eigval_network,
            eigval_network_type=eigval_network_type,
            num_layers=eigval_num_layers,
            eigval_w0=eigval_w0,
            eigval_w0_initial=eigval_w0_initial,
            eigval_context_mode=eigval_context_mode,
            gram_identity_init=gram_identity_init,
            gram_trainable=gram_trainable,
            gram_dense_parameterization=gram_dense_parameterization,
            gram_determinant_normalize=gram_determinant_normalize,
            gram_spectral_normalize=gram_spectral_normalize,
            gram_spectral_condition_max=gram_spectral_condition_max,
            stiefel_dense_parameterization=stiefel_dense_parameterization,
            spatial_dims=spatial_dims,
            aggregation_fn=aggregation_fn,
        )

    if koopman_matrix in {"unitary", "orthogonal"}:
        return DiscreteKoopmanMatrix(
            dim,
            dim,
            method=method,
            rngs=rngs,
            param_dtype=jnp.complex64 if koopman_matrix == "unitary" else jnp.float32,
        )

    if koopman_matrix in {"unconstrained_complex", "unconstrained_real"}:
        return UnconstrainedDiscreteKoopmanMatrix(
            dim,
            dim,
            rngs=rngs,
            param_dtype=jnp.complex64
            if koopman_matrix == "unconstrained_complex"
            else jnp.float32,
        )

    supported = ", ".join(sorted(KOOPMAN_MATRIX_TYPES))
    raise ValueError(f"Unknown koopman_matrix type '{koopman_matrix}'. Expected one of: {supported}.")


def is_discrete_koopman(koopman) -> bool:
    return isinstance(koopman, (DiscreteKoopmanMatrix, UnconstrainedDiscreteKoopmanMatrix))


class DiscreteKoopmanMatrix(StiefelMatrix):
    """A single matrix applied repeatedly for discrete-time Koopman evolution."""

    def __init__(self, d_in, d_out, **kwargs):
        super().__init__(d_in, d_out, **kwargs)

    def _scan_koopman_step(self, z, _):
        z_next = super().encode(z)
        return z_next, z_next

    def __call__(self, u_encoded, t):
        koopman_steps = len(t)
        state_axes = nnx.StateAxes({...: nnx.Carry})

        _, u_koopman_sequence = nnx.scan(
            DiscreteKoopmanMatrix._scan_koopman_step,
            in_axes=(state_axes, nnx.Carry, None),
            out_axes=(nnx.Carry, 1),
            length=koopman_steps,
        )(self, u_encoded, None)

        return u_koopman_sequence


class UnconstrainedDiscreteKoopmanMatrix(nnx.Module):
    """A discrete-time Koopman matrix initialized as orthogonal/unitary but trained freely."""

    def __init__(self, d_in, d_out, param_dtype, *, rngs):
        orthogonal_init = jax.nn.initializers.orthogonal()
        self.matrix = nnx.Param(orthogonal_init(rngs.params(), (d_in, d_out), param_dtype))

    def _scan_koopman_step(self, z, _):
        z_next = z @ self.matrix
        return z_next, z_next

    def __call__(self, u_encoded, t):
        koopman_steps = len(t)
        state_axes = nnx.StateAxes({...: nnx.Carry})

        _, u_koopman_sequence = nnx.scan(
            UnconstrainedDiscreteKoopmanMatrix._scan_koopman_step,
            in_axes=(state_axes, nnx.Carry, None),
            out_axes=(nnx.Carry, 1),
            length=koopman_steps,
        )(self, u_encoded, None)

        return u_koopman_sequence
