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


from gukno.utils.kernel_inits import get_kernel_init

default_kernel_init = get_kernel_init("orthogonal")
default_bias_init = initializers.zeros_init()


class HermitianMatrix(nnx.Module):
	"""Parametrices a Hermitian matrix."""
	def __init__(
		self,
		dim: int,
		*,
		dtype: tp.Optional[Dtype] = None,
		param_dtype: Dtype = jnp.complex64,
		precision: PrecisionLike = None,
		kernel_init: Initializer = default_kernel_init,
		dot_general: DotGeneralT = lax.dot_general,
		rngs: rnglib.Rngs,
	):
		self.dim = dim
		self.dtype = dtype
		self.param_dtype = param_dtype
		self.precision = precision
		self.kernel_init = kernel_init
		self.dot_general = dot_general

		#self.lower_idx = nnx.Variable(jnp.tril_indices(dim, k=-1))
		#self.diag_idx = nnx.Variable(jnp.diag_indices(dim))

		kernel_key = rngs.params()
		kernel = kernel_init(kernel_key, (dim, dim), param_dtype) # initializer
		kernel = 0.5*(kernel + kernel.T.conj()) # construct Hermitian matrix from initializer
		# extract learnable parameters (upper triangular and diagonal)

		lower_idx = jnp.tril_indices(dim, k=-1)
		diag_idx = jnp.diag_indices(dim)
		self.H_lower = nnx.Param(kernel[lower_idx])
		self.H_diag = nnx.Param(kernel[diag_idx].real) # ensure real diagonal

	@property
	def matrix(self) -> jax.Array:
		"""Construct Hermitian matrix."""
		dim = self.dim
		H_lower = self.H_lower[...]
		H_diag = self.H_diag[...]

		lower_idx = jnp.tril_indices(dim, k=-1)
		diag_idx = jnp.diag_indices(dim)

		H = jnp.zeros((dim, dim), dtype=H_lower.dtype).at[lower_idx].set(H_lower)
		H = H + H.T.conj()
		H = H.at[diag_idx].set(H_diag)
		return H

	@property
	def lower(self) -> jax.Array:
		"""Construct the lower triangular part of the matrix, including the diagonal."""
		dim = self.dim
		H_lower = self.H_lower[...]
		H_diag = self.H_diag[...]

		lower_idx = jnp.tril_indices(dim, k=-1)
		diag_idx = jnp.diag_indices(dim)

		H = jnp.zeros((dim, dim), dtype=H_lower.dtype).at[lower_idx].set(H_lower)
		H = H.at[diag_idx].set(H_diag)
		return H

	@property
	def diag(self) -> jax.Array:
		"""Construct the diagonal part of the matrix."""
		return self.H_diag[...]

class SkewHermitianMatrix(nnx.Module):
	"""Parametrices a Hermitian matrix."""
	def __init__(
		self,
		dim: int,
		*,
		dtype: tp.Optional[Dtype] = None,
		param_dtype: Dtype = jnp.complex64,
		precision: PrecisionLike = None,
		kernel_init: Initializer = default_kernel_init,
		dot_general: DotGeneralT = lax.dot_general,
		rngs: rnglib.Rngs,
		zeros_init: bool = False,
		dense_parameterization: bool = True,
	):
		self.dim = dim
		self.dense_parameterization = dense_parameterization

		if zeros_init:
			if dense_parameterization:
				self.kernel = nnx.Param(jnp.zeros((dim, dim), dtype=param_dtype))
			else:
				self.H_lower = nnx.Param(jnp.zeros((dim*(dim-1)//2,), dtype=param_dtype))
				self.H_diag = nnx.Param(jnp.zeros((dim,), dtype=jnp.float32))
		else:
			kernel_key = rngs.params()
			kernel = kernel_init(kernel_key, (dim, dim), param_dtype) # initializer
			# extract learnable parameters (upper triangular and diagonal)
			if dense_parameterization:
				self.kernel = nnx.Param(kernel)
			else:
				kernel = 0.5*(kernel + kernel.T.conj()) # construct Hermitian matrix from initializer
				lower_idx = jnp.tril_indices(dim, k=-1)
				diag_idx = jnp.diag_indices(dim)
				self.H_lower = nnx.Param(kernel[lower_idx])
				self.H_diag = nnx.Param(kernel[diag_idx].real) # ensure real diagonal

	@property
	def matrix(self) -> jax.Array:
		"""Construct Hermitian matrix."""
		dim = self.dim
		if self.dense_parameterization:
			H = self.kernel[...]
			H = 0.5*(H - H.T.conj()) # ensure skew-Hermitian
			return H
		else:
			H_lower = self.H_lower[...]
			H_diag = self.H_diag[...]

			lower_idx = jnp.tril_indices(dim, k=-1)
			diag_idx = jnp.diag_indices(dim)

			H = jnp.zeros((dim, dim), dtype=H_lower.dtype).at[lower_idx].set(H_lower)
			H = H + H.T.conj()
			H = H.at[diag_idx].set(H_diag)
			return 1j*H

	@property
	def lower(self) -> jax.Array:
		"""Construct the lower triangular part of the matrix, including the diagonal."""
		dim = self.dim
		H_lower = self.H_lower[...]
		H_diag = self.H_diag[...]

		lower_idx = jnp.tril_indices(dim, k=-1)
		diag_idx = jnp.diag_indices(dim)

		H = jnp.zeros((dim, dim), dtype=H_lower.dtype).at[lower_idx].set(H_lower)
		H = H.at[diag_idx].set(H_diag)
		return 1j*H

	@property
	def diag(self) -> jax.Array:
		"""Construct the diagonal part of the matrix."""
		return 1j*self.H_diag[...]

	def zero(self):
		if self.dense_parameterization:
			self.kernel[...] = jnp.zeros_like(self.kernel[...])
		else:
			self.H_lower[...] = jnp.zeros_like(self.H_lower[...])
			self.H_diag[...] = jnp.zeros_like(self.H_diag[...])
