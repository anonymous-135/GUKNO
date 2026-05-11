import jax
import jax.numpy as jnp
from jax import random
from flax import nnx
from flax.nnx.nn import initializers

from gukno.utils.kernel_inits import get_kernel_init
from .skew_hermitian_decompositon import SkewHermitianDecompositionMatrix
from .cholesky import CholeskyMatrix

default_kernel_init = get_kernel_init("orthogonal")
default_bias_init = initializers.zeros_init()
class Identity(nnx.Module):

	def __init__(self, dim):
		self.dim = dim
		self.encode = nnx.identity
		self.decode = nnx.identity

	@property
	def matrix(self):
		return jnp.eye(self.dim, dtype=jnp.float32)

def expm_multiply_batched(eigvals, x, t=1.0):
	"""
	eigvals: (m/2,) or (batch, m/2)
	x: (batch, ..., m)
	t: (T,)

	Returns:
		(batch, T, ..., m)
	"""
	num_batch_dims = x.ndim - 2

	# Add batch dimension to eigvals
	eigvals = jnp.expand_dims(jnp.atleast_2d(eigvals), tuple(range(1, num_batch_dims+1))) # (batch, T, ..., m)

	# Add batch dimension to t
	t = jnp.expand_dims(jnp.atleast_2d(t), tuple(range(2, num_batch_dims+2))) # (batch, T, ...)

	# Multiply eigenvalues with time points
	lam_t = t * eigvals
	diag = jnp.exp(1j*lam_t)

	return x * diag - x

class UnitaryDecompositionMatrix(nnx.Module):
	def __init__(
     	self, dim,
		rank = None,
		spatial_dims = 1,
     	*,
		eigval_network = True,
		gram_matrix = True,
		param_dtype = jnp.complex64,
		kernel_init = default_kernel_init,
		rngs,
		method = "cayley",
		dropout = 0.0,
		complex_weights = True,
		complex_input = False,
		num_layers = 2,
		eigval_network_type="mlp",
		eigval_w0=30.0,
		eigval_w0_initial=30.0,
		gram_identity_init=True,
		gram_dense_parameterization=True,
		stiefel_dense_parameterization=True,
		aggregation_fn=nnx.identity,
		):
		self.rank = rank
		self.dim = dim
		self.S = SkewHermitianDecompositionMatrix(
			dim,
			self.rank,
			eigval_network=eigval_network,
			param_dtype=param_dtype,
			kernel_init=kernel_init,
			rngs=rngs,
			method=method,
			complex_weights=complex_weights,
			complex_input=complex_input,
			spatial_dims=spatial_dims,
			num_layers=num_layers,
			eigval_network_type=eigval_network_type,
			eigval_w0=eigval_w0,
			eigval_w0_initial=eigval_w0_initial,
			stiefel_dense_parameterization=stiefel_dense_parameterization,
		)
		if gram_matrix:
			self.R = CholeskyMatrix(
				dim,
				rngs=rngs,
				param_dtype=param_dtype,
				identity_init=gram_identity_init,
				dense_parameterization=gram_dense_parameterization,
			)
		else:
			self.R = Identity(dim)
		self.aggregation_fn = aggregation_fn
		self.dropout = nnx.Dropout(dropout, rngs=rngs)

	def __call__(self, x, t=1.0):
		"""Compute the action of the unitary matrix on a vector v, U @ v."""
		with jax.default_matmul_precision("highest"):
			x = jnp.expand_dims(x, 1) # add time dimension
			v_1 = self.R.encode(x)
			v_2 = self.S.Q.decode(v_1)
			eigvals = self.S.eigvals(self.aggregation_fn(x.squeeze(1)))
			v_3 = expm_multiply_batched(
				eigvals,
				v_2,
				t,
			)
			v_4 = self.S.Q.encode(v_3)
			out = x + self.R.decode(v_4)
			return self.dropout(out)

	def matrix(self, eigvals = None, t=1.0):
		with jax.default_matmul_precision("highest"):
			R = self.R.matrix.T
			I = jnp.eye(R.shape[0], dtype=R.dtype)
			R_inv = jax.lax.linalg.triangular_solve(R, I)
			Q = self.S.Q.matrix
			Q_inv = Q.T.conj()

			if eigvals is None:
				eigvals = random.normal(random.key(0), Q.shape[1])

			return I + R_inv @ Q @ jnp.diag(jnp.exp(1j * eigvals * t)-1) @ Q_inv @ R
