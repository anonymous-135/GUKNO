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
    # Defaults for models saved before these attributes existed.
    determinant_normalize = False
    spectral_normalize = False
    spectral_condition_max = 0.0
    trainable = True

    def __init__(
        self,
        dim: int,
        *,
        param_dtype: Dtype = jnp.float32,
        kernel_init: Initializer = default_kernel_init,
        rngs: rnglib.Rngs,
        identity_init = True,
        dense_parameterization = True,
        determinant_normalize = False,
        spectral_normalize = False,
        spectral_condition_max = 0.0,
        eps = 1e-4,
        trainable = True,
        ):
        self.dim = dim
        self.kernel_init = kernel_init
        self.param_dtype = param_dtype
        self.dense_parameterization = dense_parameterization
        self.determinant_normalize = determinant_normalize
        self.spectral_normalize = spectral_normalize
        self.trainable = bool(trainable)
        self.spectral_condition_max = float(spectral_condition_max)
        if self.spectral_condition_max < 0.0 or (
            0.0 < self.spectral_condition_max < 1.0
        ):
            raise ValueError(
                "spectral_condition_max must be zero (disabled) or at least one."
            )
        if self.spectral_condition_max and not self.spectral_normalize:
            raise ValueError(
                "spectral_condition_max requires spectral_normalize=True."
            )
        if self.determinant_normalize and self.spectral_normalize:
            raise ValueError(
                "determinant and spectral normalization cannot be combined."
            )
        if identity_init:
            L = jnp.eye(dim, dtype=param_dtype)
        else:
            kernel_key = rngs.params()
            kernel = kernel_init(kernel_key, (dim, dim), param_dtype) # initializer
            L = jnp.linalg.cholesky(kernel.conj().T @ kernel)

        if self.dense_parameterization:
            L = L.at[jnp.diag_indices(dim)].set(jnp.log(jnp.expm1(jnp.diag(L).real)))
            self.L = nnx.Param(L) if trainable else nnx.Variable(L)
        else:
            lower_idx = np.tril_indices(dim, -1)
            lower = L[lower_idx]
            diag = jnp.log(jnp.expm1(jnp.diag(L).real))
            self.lower = nnx.Param(lower) if trainable else nnx.Variable(lower)
            self.diag = nnx.Param(diag) if trainable else nnx.Variable(diag)
        self.eps = eps

    def set_gram_matrix(self, gram: jax.Array | np.ndarray) -> None:
        """Install a fixed SPD Gram matrix using the runtime row convention.

        The stored lower-triangular factor ``L`` is applied as ``x @ L`` and
        therefore materializes ``G = conj(L) @ L.T``.  This setter is intended
        for corpus-calibrated, non-trainable factors and writes the underlying
        NNX Variables directly so the value is included in checkpoints.
        """
        if self.determinant_normalize or self.spectral_normalize:
            raise ValueError(
                "set_gram_matrix requires determinant and spectral "
                "normalization to be disabled; regularize the target Gram "
                "matrix before installing it."
            )

        gram_array = np.asarray(gram)
        if gram_array.shape != (self.dim, self.dim):
            raise ValueError(
                f"Expected a ({self.dim}, {self.dim}) Gram matrix, got "
                f"{gram_array.shape}."
            )
        if not np.all(np.isfinite(gram_array)):
            raise ValueError("Gram matrix entries must all be finite.")
        if not np.allclose(
            gram_array,
            gram_array.T.conj(),
            rtol=1e-6,
            atol=1e-7,
        ):
            raise ValueError("Gram matrix must be Hermitian.")

        gram_array = 0.5 * (gram_array + gram_array.T.conj())
        eigenvalues = np.linalg.eigvalsh(gram_array).real
        if eigenvalues[0] <= 0.0:
            raise ValueError(
                "Gram matrix must be positive definite; smallest eigenvalue "
                f"was {eigenvalues[0]:.6g}."
            )

        # conj(G) = L L^*, hence G = conj(L) L.T as required by the row-valued
        # observable convention used in ``gram_matrix``.
        factor = np.linalg.cholesky(gram_array.conj())
        diagonal = np.diag(factor).real - float(self.eps)
        if np.any(diagonal <= 0.0):
            raise ValueError(
                "The Cholesky diagonal must exceed eps before inverse-softplus "
                "packing."
            )
        # Stable inverse softplus: log(exp(x) - 1) = x + log(1 - exp(-x)).
        raw_diagonal = diagonal + np.log(-np.expm1(-diagonal))

        if self.dense_parameterization:
            packed = np.tril(factor)
            packed[np.diag_indices(self.dim)] = raw_diagonal.astype(
                packed.dtype
            )
            self.L[...] = jnp.asarray(packed, dtype=self.param_dtype)
        else:
            lower_idx = np.tril_indices(self.dim, -1)
            self.lower[...] = jnp.asarray(
                factor[lower_idx],
                dtype=self.param_dtype,
            )
            self.diag[...] = jnp.asarray(
                raw_diagonal,
                dtype=jnp.asarray(self.diag[...]).dtype,
            )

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
            diag = nnx.softplus(self.diag[...]) + self.eps
            L = jnp.astype(jnp.diag(diag), self.param_dtype).at[lower_idx].set(self.lower[...])
        if self.determinant_normalize:
            # G = R^* R and R = L.T in the Koopman factorization.  Positive
            # Cholesky diagonals give log det(G) = 2 sum(log(diag(L))).
            # Scaling L by the inverse geometric mean of its diagonal makes
            # det(G) exactly one without changing its condition number.
            log_scale = jnp.mean(jnp.log(jnp.diag(L).real))
            L = L * jnp.exp(-log_scale).astype(L.dtype)
        if self.spectral_normalize:
            # Standard spectral normalization fixes sigma_max(L)=1. Since a
            # scalar multiple cancels from R^{-1} U R, this is primarily a
            # control unless a lower spectral bound is also requested.
            gram = L.conj() @ L.T
            eigenvalues = jnp.linalg.eigvalsh(gram).real
            largest = jnp.maximum(
                eigenvalues[-1],
                jnp.finfo(eigenvalues.dtype).tiny,
            )
            normalized = L / jnp.sqrt(largest).astype(L.dtype)
            if self.spectral_condition_max:
                if self.spectral_condition_max == 1.0:
                    normalized_gram = jnp.eye(
                        self.dim,
                        dtype=gram.dtype,
                    )
                else:
                    # Isotropic spectral loading raises the lower edge enough
                    # to enforce the requested condition number. Unlike hard
                    # eigenvalue clipping, this does not differentiate
                    # eigenvectors and is stable at the identity initialization.
                    loading = jnp.maximum(
                        (
                            largest
                            - self.spectral_condition_max * eigenvalues[0]
                        )
                        / (self.spectral_condition_max - 1.0),
                        0.0,
                    )
                    normalized_gram = (
                        gram
                        + loading.astype(gram.dtype)
                        * jnp.eye(self.dim, dtype=gram.dtype)
                    ) / (largest + loading).astype(gram.dtype)
                normalized_gram = 0.5 * (
                    normalized_gram + normalized_gram.T.conj()
                )
                # Runtime row observables use L with G=conj(L)@L.T,
                # hence Cholesky is applied to conj(G).
                normalized = jnp.linalg.cholesky(normalized_gram.conj())
            L = normalized
        return L

    @property
    def gram_logdet(self) -> jax.Array:
        """Log determinant of the effective Gram matrix G = R^* R."""
        return self.gram_statistics()[0]

    @property
    def gram_matrix(self) -> jax.Array:
        """Materialize the effective Hermitian Gram matrix ``G = R^* R``.

        The runtime factor is stored as the lower-triangular matrix ``L`` and
        applied to row-valued observables as ``x @ L``.  The mathematical
        factor in the Koopman similarity transform is ``R = L.T``, hence
        ``G = R^* R = conj(L) @ L.T``.
        """
        matrix = self.matrix
        return matrix.conj() @ matrix.T

    @property
    def gram_trace(self) -> jax.Array:
        """Trace of the effective Gram matrix G = R^* R."""
        return self.gram_statistics()[1]

    def gram_statistics(self) -> tuple[jax.Array, jax.Array]:
        """Return ``(log det(G), trace(G))`` from one factor materialization."""
        matrix = self.matrix
        logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(matrix).real))
        trace = jnp.sum(jnp.abs(matrix) ** 2).real
        return logdet, trace
