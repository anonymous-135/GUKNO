from __future__ import annotations

from math import prod

from flax import nnx
import jax
import jax.numpy as jnp


FIXED_CHANNEL_MIXING_TYPES = frozenset(
    {
        "unitary",
        "permutation",
        "svd_volume_preserving",
    }
)

LEARNABLE_CHANNEL_MIXING_TYPES = frozenset(
    {
        "lu_learnable",
        "unitary_learnable",
        "svd_volume_preserving_learnable",
    }
)

CHANNEL_MIXING_TYPES = frozenset(
    {"lu"} | FIXED_CHANNEL_MIXING_TYPES | LEARNABLE_CHANNEL_MIXING_TYPES
)


def _is_complex_dtype(dtype) -> bool:
    return jnp.issubdtype(jnp.dtype(dtype), jnp.complexfloating)


def _random_normal(key, shape, dtype):
    return jax.random.normal(key, shape, dtype=jnp.dtype(dtype))


def high_precision_inverse(matrix):
    """Invert in float64/complex128, then return the original storage dtype."""
    storage_dtype = matrix.dtype
    inverse_dtype = (
        jnp.complex128 if _is_complex_dtype(storage_dtype) else jnp.float64
    )
    with jax.enable_x64(True), jax.default_matmul_precision("highest"):
        inverse = jnp.linalg.inv(matrix.astype(inverse_dtype))
    return inverse.astype(storage_dtype)


def _unitary_from_normal(key, dim: int, dtype):
    matrix = _random_normal(key, (dim, dim), dtype)
    q, r = jnp.linalg.qr(matrix)
    diagonal = jnp.diag(r)
    epsilon = jnp.finfo(diagonal.real.dtype).eps
    if _is_complex_dtype(dtype):
        phase = diagonal / jnp.maximum(jnp.abs(diagonal), epsilon)
    else:
        phase = jnp.where(diagonal < 0, -1, 1).astype(dtype)
    return q * phase.conj()


def _validate_singular_value_bounds(
    min_singular_value: float,
    max_singular_value: float,
) -> None:
    if min_singular_value <= 0:
        raise ValueError("min_singular_value must be positive.")
    if max_singular_value < min_singular_value:
        raise ValueError(
            "max_singular_value must be greater than or equal to "
            "min_singular_value."
        )


def _singular_values(
    dim: int,
    *,
    dtype,
    min_singular_value: float,
    max_singular_value: float,
    volume_preserving: bool,
):
    _validate_singular_value_bounds(min_singular_value, max_singular_value)
    real_dtype = jnp.empty((), dtype=dtype).real.dtype
    if volume_preserving:
        condition_number = max_singular_value / min_singular_value
        maximum = jnp.sqrt(jnp.asarray(condition_number, dtype=real_dtype))
        minimum = 1.0 / maximum
    else:
        maximum = jnp.asarray(max_singular_value, dtype=real_dtype)
        minimum = jnp.asarray(min_singular_value, dtype=real_dtype)
    return jnp.geomspace(maximum, minimum, dim).astype(real_dtype)


def make_fixed_channel_matrices(
    matrix_type: str,
    dim: int,
    *,
    key,
    dtype=jnp.float32,
    min_singular_value: float = 0.5,
    max_singular_value: float = 2.0,
):
    """Construct a fixed channel matrix and its explicitly chosen inverse."""
    if matrix_type not in FIXED_CHANNEL_MIXING_TYPES:
        raise ValueError(
            f"Unknown fixed channel-mixing type '{matrix_type}'. Expected one of "
            f"{sorted(FIXED_CHANNEL_MIXING_TYPES)}."
        )
    if dim <= 0:
        raise ValueError("dim must be positive.")

    dtype = jnp.dtype(dtype)
    identity = jnp.eye(dim, dtype=dtype)

    if matrix_type == "unitary":
        matrix = _unitary_from_normal(key, dim, dtype)
        return matrix, matrix.conj().T

    if matrix_type == "permutation":
        permutation = jax.random.permutation(key, dim)
        matrix = identity[permutation]
        return matrix, matrix.T

    singular_values = _singular_values(
        dim,
        dtype=dtype,
        min_singular_value=min_singular_value,
        max_singular_value=max_singular_value,
        volume_preserving=True,
    )
    left_key, right_key = jax.random.split(key)
    left = _unitary_from_normal(left_key, dim, dtype)
    right = _unitary_from_normal(right_key, dim, dtype)
    matrix = (left * singular_values) @ right.conj().T
    inverse = (right * (1.0 / singular_values)) @ left.conj().T
    return matrix, inverse


class _ChannelMixing(nnx.Module):
    """Shared channel transform and log-Jacobian implementation."""

    def encode(self, x):
        return x @ self.matrix.T

    def decode(self, y):
        return y @ self.inverse_matrix.T

    def encode_and_ldj(self, x, ldj, spatial_dims=None):
        x = self.encode(x)
        spatial_shape = (
            x.shape[:-1]
            if spatial_dims is None
            else x.shape[-spatial_dims - 1 : -1]
        )
        factor = 2 if _is_complex_dtype(self.matrix.dtype) else 1
        ldj += factor * prod(spatial_shape) * self.log_abs_determinant
        return x, ldj

    def decode_and_ldj(self, y, ldj, spatial_dims=None):
        y = self.decode(y)
        spatial_shape = (
            y.shape[:-1]
            if spatial_dims is None
            else y.shape[-spatial_dims - 1 : -1]
        )
        factor = 2 if _is_complex_dtype(self.matrix.dtype) else 1
        ldj -= factor * prod(spatial_shape) * self.log_abs_determinant
        return y, ldj


class FixedChannelMixing(_ChannelMixing):
    """A fixed invertible channel map with no trainable parameters."""

    def __init__(
        self,
        dim: int,
        *,
        matrix_type: str,
        rngs: nnx.Rngs,
        param_dtype=jnp.float32,
        min_singular_value: float = 0.5,
        max_singular_value: float = 2.0,
    ):
        self.dim = dim
        self.matrix_type = matrix_type
        matrix, inverse = make_fixed_channel_matrices(
            matrix_type,
            dim,
            key=rngs.params(),
            dtype=param_dtype,
            min_singular_value=min_singular_value,
            max_singular_value=max_singular_value,
        )
        self._matrix = nnx.Variable(matrix)
        self._inverse_matrix = nnx.Variable(inverse)
        log_abs_determinant = jnp.linalg.slogdet(matrix)[1].real
        self._log_abs_determinant = nnx.Variable(log_abs_determinant)

    @property
    def matrix(self):
        return self._matrix[...]

    @property
    def inverse_matrix(self):
        return self._inverse_matrix[...]

    @property
    def log_abs_determinant(self):
        return self._log_abs_determinant[...]


class LearnableSVDChannelMixing(_ChannelMixing):
    """Trainable SVD factors with positive, explicitly invertible spectrum."""

    def __init__(
        self,
        dim: int,
        *,
        rngs: nnx.Rngs,
        param_dtype=jnp.float32,
        min_singular_value: float = 0.5,
        max_singular_value: float = 2.0,
        volume_preserving: bool = False,
        method: str = "cayley",
        dense_parameterization: bool = True,
    ):
        from gukno.matrices.stiefel import StiefelMatrix

        self.volume_preserving = volume_preserving
        self.left_stiefel = StiefelMatrix(
            dim,
            dim,
            method=method,
            rngs=rngs,
            param_dtype=param_dtype,
            dense_parameterization=dense_parameterization,
        )
        self.right_stiefel = StiefelMatrix(
            dim,
            dim,
            method=method,
            rngs=rngs,
            param_dtype=param_dtype,
            dense_parameterization=dense_parameterization,
        )
        singular_values = _singular_values(
            dim,
            dtype=param_dtype,
            min_singular_value=min_singular_value,
            max_singular_value=max_singular_value,
            volume_preserving=volume_preserving,
        )
        self.log_singular_values = nnx.Param(jnp.log(singular_values))

    @property
    def effective_log_singular_values(self):
        log_values = self.log_singular_values[...]
        if self.volume_preserving:
            log_values = log_values - jnp.mean(log_values)
        return log_values

    @property
    def singular_values(self):
        return jnp.exp(self.effective_log_singular_values)

    @property
    def matrix(self):
        left = self.left_stiefel.matrix
        right = self.right_stiefel.matrix
        return (left * self.singular_values) @ right.conj().T

    @property
    def inverse_matrix(self):
        left = self.left_stiefel.matrix
        right = self.right_stiefel.matrix
        return (right * (1.0 / self.singular_values)) @ left.conj().T

    @property
    def log_abs_determinant(self):
        return jnp.sum(self.effective_log_singular_values)
