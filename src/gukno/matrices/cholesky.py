import jax
import jax.numpy as jnp
import numpy as np

from flax import nnx
from flax.nnx import rnglib
from flax.nnx.nn import initializers
from flax.typing import (
	Dtype,
	Initializer,
)

from jax.lax.linalg import triangular_solve
from gukno.utils.kernel_inits import get_kernel_init


#default_kernel_init = lambda key, shape, dtype: jax.random.normal(key, shape, dtype=dtype)
default_kernel_init = get_kernel_init("orthogonal")
default_bias_init = initializers.zeros_init()

class CholeskyMatrix(nnx.Module):
    def __init__(
        self,
        dim: int,
        *,
        param_dtype: Dtype = jnp.float32,
        kernel_init: Initializer = default_kernel_init,
        rngs: rnglib.Rngs,
        identity_init = True,
        dense_parameterization = True,
        eps = 1e-4,
        ):
        self.dim = dim
        self.kernel_init = kernel_init
        self.param_dtype = param_dtype
        self.dense_parameterization = dense_parameterization
        if identity_init:
            L = jnp.eye(dim, dtype=param_dtype)
        else:
            kernel_key = rngs.params()
            kernel = kernel_init(kernel_key, (dim, dim), param_dtype) # initializer
            L = jnp.linalg.cholesky(kernel.conj().T @ kernel)

        if self.dense_parameterization:
            L = L.at[jnp.diag_indices(dim)].set(jnp.log(jnp.expm1(jnp.diag(L).real)))
            self.L = nnx.Param(L)
        else:
            lower_idx = np.tril_indices(dim, -1)
            self.lower = nnx.Param(L[lower_idx])
            self.diag = nnx.Param(jnp.log(jnp.expm1(jnp.diag(L).real)))
        self.eps = eps

    def __call__(self, x):
        """ Computes batched mat-vec multiplication R@x, where R is upper triangular matrix."""
        return x @ self.matrix

    def encode(self, x):
        "Matrix multiplication"
        return x @ self.matrix

    def decode(self, x):
        "Inverse"
        return triangular_solve(
            self.matrix,
            x.reshape(-1, self.dim),
            lower=True,
            ).reshape(x.shape)

    @property
    def matrix(self) -> jax.Array:
        """The matrix is implemented as a lower triangular matrix, so we avoid transposition."""
        if self.dense_parameterization:
            L = jnp.tril(self.L[...])
            diag_idx = np.diag_indices(self.dim)
            L = L.at[diag_idx].set(nnx.softplus(L[diag_idx].real) + self.eps)
        else:
            lower_idx = np.tril_indices(self.dim, -1)
            diag = nnx.softplus(self.diag.value) + self.eps
            L = jnp.astype(jnp.diag(diag), self.param_dtype).at[lower_idx].set(self.lower.value)
        return L