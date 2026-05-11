import typing as tp

import jax
import jax.numpy as jnp
from jax import lax

from flax import nnx
from flax.nnx import rnglib
from flax.nnx.nn import initializers
from flax.typing import (
	Dtype,
	Initializer,
	PrecisionLike,
	DotGeneralT,
)

Array = jax.Array
Axis = int
Size = int


from gukno.utils.kernel_inits import get_kernel_init

default_kernel_init = get_kernel_init("orthogonal")
default_bias_init = initializers.zeros_init()

class SkewSymmetricMatrix(nnx.Module):
	def __init__(
		self,
		dim: int,
		*,
		dtype: tp.Optional[Dtype] = None,
		param_dtype: Dtype = jnp.float32,
		precision: PrecisionLike = None,
		kernel_init: Initializer = default_kernel_init,
		dot_general: DotGeneralT = lax.dot_general,
		rngs: rnglib.Rngs,
		zeros_init: bool = False,
	):
		self.dim = dim
		self.dtype = dtype
		self.param_dtype = param_dtype
		self.precision = precision
		self.kernel_init = kernel_init
		self.dot_general = dot_general

		if zeros_init:
			self.S_lower = nnx.Param(jnp.zeros((dim*(dim-1)//2,), dtype=param_dtype))
		else:
			kernel_key = rngs.params()
			kernel = kernel_init(kernel_key, (dim, dim), param_dtype) # initializer
			kernel = 0.5*(kernel - kernel.T) # construct skew-symmetric matrix from initializer
			# extract learnable parameters (upper triangular and diagonal)

			lower_idx = jnp.tril_indices(dim, k=-1)
			self.S_lower = nnx.Param(kernel[lower_idx])

	@property
	def matrix(self) -> Array:
		"""Construct Hermitian matrix."""
		lower = self.lower
		return lower - lower.T

	@property
	def lower(self) -> Array:
		"""Construct the lower triangular part of the matrix, including the diagonal."""
		dim = self.dim
		S_lower = self.S_lower[...]

		lower_idx = jnp.tril_indices(dim, k=-1)

		S = jnp.zeros((dim, dim), dtype=S_lower.dtype).at[lower_idx].set(S_lower)
		return S

	def zero(self):
		self.S_lower[...] = jnp.zeros_like(self.S_lower[...])


"""
Can also store a dense matrix A which is projected to a skew-symmetric matrix through 0.5*(A - A^T)
"""
class SkewSymmetricMatrixDense(nnx.Module):
	def __init__(self, dim, *, rngs, param_dtype = jnp.float32, zeros_init = False, kernel_init = default_kernel_init):
		if zeros_init:
			self.S = nnx.Param(jnp.zeros((dim, dim), dtype=param_dtype))
		else:
			kernel_key = rngs.params()
			kernel = kernel_init(kernel_key, (dim, dim), param_dtype) # initializer
			self.S = nnx.Param(kernel)

	@property
	def matrix(self) -> Array:
		"""Construct Hermitian matrix."""
		return 0.5*(self.S - self.S.T)

	@property
	def lower(self) -> Array:
		"""Construct the lower triangular part of the matrix, including the diagonal."""
		mat = self.matrix
		return jnp.tril(mat, k=-1)

	def zero(self):
		self.S[...] = jnp.zeros_like(self.S[...])