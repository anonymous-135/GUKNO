from flax import nnx
import jax
import jax.numpy as jnp
from jax.scipy.linalg import lu_solve, lu_factor
from jax.lax.linalg import lu_pivots_to_permutation
import numpy as np
from math import prod

from gukno.matrices.fixed_channel_mixing import high_precision_inverse
from gukno.utils.kernel_inits import get_kernel_init

default_kernel_init = get_kernel_init("orthogonal")


def _as_trainable(value, trainable):
    return nnx.Param(value) if trainable else nnx.Variable(value)


def _is_complex_dtype(dtype):
    return jnp.issubdtype(jnp.dtype(dtype), jnp.complexfloating)


class DerivedCache(nnx.Cache):
    """Reconstructable state that should not be serialized."""


class LUDecomposition(nnx.Module):
    # Models saved before this attribute existed always rebuilt the matrix from
    # its factors, which is the behaviour of the trainable case.
    trainable = True

    def __init__(
        self,
        dim,
        *,
        rngs,
        param_dtype=jnp.float32,
        trainable=False,
        clamp_log_scale=True,
        log_scale_clamp=1.9,
        eps=1e-12,
    ):
        self.dim = dim
        self.param_dtype = param_dtype
        self.clamp_log_scale = clamp_log_scale
        self.log_scale_clamp = log_scale_clamp
        self.eps = eps
        self.trainable = trainable

        W = default_kernel_init(rngs.params(), (dim, dim), param_dtype)
        lu, piv = lu_factor(W)

        lower_idx = np.tril_indices(dim, -1)
        upper_idx = np.triu_indices(dim, 1)

        self.piv = nnx.Variable(piv)

        diag = jnp.diag(lu)
        if _is_complex_dtype(param_dtype):
            phase = diag / (jnp.abs(diag) + eps)
        else:
            phase = jnp.sign(diag).astype(param_dtype)
        self.phase_s = nnx.Variable(phase)

        # We need log_s such that clamp(log_s) = jnp.log(jnp.abs(jnp.diag(lu)))
        log_s_target = jnp.log(jnp.abs(diag) + eps)
        # clamp_inverse = alpha * tan(y * pi / (2 * alpha))
        alpha = log_scale_clamp
        clamp_eps = 1e-4
        if clamp_log_scale:
            log_s_target = jnp.clip(log_s_target, -alpha + clamp_eps, alpha - clamp_eps)
            log_s = alpha * jnp.tan(log_s_target * jnp.pi / (2 * alpha))
        else:
            log_s = log_s_target

        self.L = _as_trainable(lu[lower_idx], trainable)
        self.U = _as_trainable(lu[upper_idx], trainable)
        self.log_s = _as_trainable(log_s, trainable)

        if not trainable:
            # Fixed mixers never need to rebuild their factors.  Cache both
            # directions once; Cache state is intentionally omitted from
            # checkpoints and refreshed from the legacy LU state on restore.
            matrix = self._matrix_from_factors()
            self._matrix_cache = DerivedCache(matrix)
            self._inverse_matrix_cache = DerivedCache(
                high_precision_inverse(matrix)
            )

    @property
    def matrix(self):
        if not self.trainable:
            return self._matrix_cache[...]
        return self._matrix_from_factors()

    def _matrix_from_factors(self):
        perm = lu_pivots_to_permutation(self.piv[...], self.dim)
        P = jnp.eye(self.dim)[perm]
        return P.T @ (self.l_matrix @ self.u_matrix)

    @property
    def inverse_matrix(self):
        if not self.trainable:
            return self._inverse_matrix_cache[...]
        return high_precision_inverse(self.matrix)

    def refresh_cache(self):
        """Refresh derived fixed matrices after restoring their LU state."""
        if self.trainable:
            return
        matrix = self._matrix_from_factors()
        self._matrix_cache[...] = matrix
        self._inverse_matrix_cache[...] = high_precision_inverse(matrix)

    @property
    def l_matrix(self):
        lower_idx = np.tril_indices(self.dim, -1)
        L = jnp.eye(self.dim, dtype=self.param_dtype).at[lower_idx].set(self.L[...])
        return L

    @property
    def u_matrix(self):
        upper_idx = np.triu_indices(self.dim, 1)
        log_s = self.effective_log_s
        s = self.phase_s[...] * jnp.exp(log_s)
        U = jnp.diag(s).at[upper_idx].set(self.U[...])
        return U

    @property
    def effective_log_s(self):
        if self.clamp_log_scale:
            return self.clamp(self.log_s[...])
        return self.log_s[...]

    def encode(self, x):
        return x @ self.matrix.T

    def decode(self, y):
        if not self.trainable:
            return y @ self.inverse_matrix.T

        lu = self.l_matrix + self.u_matrix - jnp.eye(self.dim, dtype=self.param_dtype)
        return jax.vmap(lu_solve, (None, 0))(
            (lu, self.piv[...]),
            y.reshape(-1, self.dim),
        ).reshape(y.shape)

    def encode_and_ldj(self, x, ldj, spatial_dims=None):
        x = self.encode(x)
        spatial_shape = x.shape[:-1] if spatial_dims is None else x.shape[-spatial_dims - 1:-1]
        ldj += self._ldj_factor() * prod(spatial_shape) * self.effective_log_s.sum()
        return x, ldj

    def decode_and_ldj(self, y, ldj, spatial_dims=None):
        y = self.decode(y)
        spatial_shape = y.shape[:-1] if spatial_dims is None else y.shape[-spatial_dims - 1:-1]
        ldj -= self._ldj_factor() * prod(spatial_shape) * self.effective_log_s.sum()
        return y, ldj

    def _ldj_factor(self):
        return 2 if _is_complex_dtype(self.param_dtype) else 1

    def clamp(self, s, alpha=None):
        alpha = self.log_scale_clamp if alpha is None else alpha
        return 2*alpha/jnp.pi * jnp.arctan(s/alpha)
