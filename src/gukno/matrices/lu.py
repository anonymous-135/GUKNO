from flax import nnx
import jax
import jax.numpy as jnp
from jax.scipy.linalg import lu_solve, lu_factor
from jax.lax.linalg import lu_pivots_to_permutation
import numpy as np
from math import prod

from gukno.utils.kernel_inits import get_kernel_init

default_kernel_init = get_kernel_init("orthogonal")

class LUDecomposition(nnx.Module):
    def __init__(self, dim, *, rngs, param_dtype=jnp.float32, trainable=False):
        self.dim = dim
        self.param_dtype = param_dtype

        W = default_kernel_init(rngs.params(), (dim, dim), param_dtype)
        lu, piv = lu_factor(W)

        lower_idx = np.tril_indices(dim, -1)
        upper_idx = np.triu_indices(dim, 1)

        self.piv = nnx.Variable(piv)

        self.sign_s = nnx.Variable(jnp.sign(jnp.diag(lu)))
        
        # We need log_s such that clamp(log_s) = jnp.log(jnp.abs(jnp.diag(lu)))
        log_s_target = jnp.log(jnp.abs(jnp.diag(lu)))
        # clamp_inverse = alpha * tan(y * pi / (2 * alpha))
        alpha = 1.9
        eps = 1e-4
        log_s_target = jnp.clip(log_s_target, -alpha + eps, alpha - eps)
        inv_log_s = alpha * jnp.tan(log_s_target * jnp.pi / (2 * alpha))

        if trainable:
            self.L = nnx.Param(lu[lower_idx])
            self.U = nnx.Param(lu[upper_idx])
            self.log_s = nnx.Param(inv_log_s)
        else:
            self.L = nnx.Variable(lu[lower_idx])
            self.U = nnx.Variable(lu[upper_idx])
            self.log_s = nnx.Variable(inv_log_s)

    @property
    def matrix(self):
        perm = lu_pivots_to_permutation(self.piv.value, self.dim)
        P = jnp.eye(self.dim)[perm]
        return P.T @ (self.l_matrix @ self.u_matrix)

    @property
    def l_matrix(self):
        lower_idx = np.tril_indices(self.dim, -1)
        L = jnp.eye(self.dim, dtype=self.param_dtype).at[lower_idx].set(self.L.value)
        return L

    @property
    def u_matrix(self):
        upper_idx = np.triu_indices(self.dim, 1)
        s = self.sign_s.value * jnp.exp(self.clamp(self.log_s))
        U = jnp.diag(s).at[upper_idx].set(self.U.value)
        return U

    def encode(self, x):
        return x @ self.matrix.T

    def decode(self, y):
        lu = self.l_matrix + self.u_matrix - jnp.eye(self.dim)
        return jax.vmap(lu_solve, (None, 0))((lu, self.piv.value), y.reshape(-1, self.dim)).reshape(y.shape)

    def encode_and_ldj(self, x, ldj, spatial_dims=None):
        x = self.encode(x)
        spatial_shape = x.shape[:-1] if spatial_dims is None else x.shape[-spatial_dims - 1:-1]
        ldj += prod(spatial_shape) * self.clamp(self.log_s).sum()
        return x, ldj

    def decode_and_ldj(self, y, ldj, spatial_dims=None):
        y = self.decode(y)
        spatial_shape = y.shape[:-1] if spatial_dims is None else y.shape[-spatial_dims - 1:-1]
        ldj -= prod(spatial_shape) * self.clamp(self.log_s).sum()
        return y, ldj

    def clamp(self, s, alpha = 1.9):
        return 2*alpha/jnp.pi * jnp.arctan(s/alpha)


#perm = lu_pivots_to_permutation(self.piv.value, self.dim)
#y_perm = y[:, perm]
#Y = solve_triangular(self.l_matrix, y_perm.T, lower=True, unit_diagonal=True)
#X = solve_triangular(self.u_matrix, Y, lower=False).T
#return X
