import jax
import jax.numpy as jnp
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
	# Defaults for models saved before these attributes existed.
	eigval_context_mode = "full"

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
		eigval_context_mode="full",
		gram_identity_init=True,
		gram_trainable=True,
		gram_dense_parameterization=True,
		gram_determinant_normalize=False,
		gram_spectral_normalize=False,
		gram_spectral_condition_max=0.0,
		stiefel_dense_parameterization=True,
		aggregation_fn=nnx.identity,
		):
		if eigval_context_mode not in {
			"full", "inactive", "invariants", "action_invariants"
		}:
			raise ValueError(
				"eigval_context_mode must be 'full', 'inactive', "
				"'invariants', or 'action_invariants'."
			)
		self.rank = rank
		self.dim = dim
		self.eigval_context_mode = eigval_context_mode
		action_dim = dim if not rank else min(rank, dim)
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
			eigval_in_channels=(
				dim + action_dim
				if eigval_context_mode == "action_invariants"
				else dim
			),
			stiefel_dense_parameterization=stiefel_dense_parameterization,
		)
		if gram_matrix:
			self.R = CholeskyMatrix(
				dim,
				rngs=rngs,
				param_dtype=param_dtype,
				identity_init=gram_identity_init,
				trainable=gram_trainable,
				dense_parameterization=gram_dense_parameterization,
				determinant_normalize=gram_determinant_normalize,
				spectral_normalize=gram_spectral_normalize,
				spectral_condition_max=gram_spectral_condition_max,
			)
		else:
			self.R = Identity(dim)
		self.aggregation_fn = aggregation_fn
		self.dropout = nnx.Dropout(dropout, rngs=rngs)

	def inactive_coordinates(self, x):
		"""Project observables onto the structural zero-generator subspace.

		The returned coordinates live in the whitened ambient basis.  This
		basis-free expression avoids constructing an arbitrary complement of
		``Q`` and matches the row-vector action used by ``__call__``.
		"""
		whitened = self.R.encode(x)
		active = self.S.Q.encode(self.S.Q.decode(whitened))
		return whitened - active

	def inactive_context(self, x):
		"""Aggregate a function latent and return its inactive coordinates."""
		return self.inactive_coordinates(self.aggregation_fn(x))

	def active_actions(self, x):
		"""Return spatially aggregated powers of the active complex modes."""
		whitened = self.R.encode(x)
		modal = self.S.Q.decode(whitened)
		return self.aggregation_fn(jnp.abs(modal) ** 2)

	def invariant_context(self, x):
		"""Return inactive coordinates plus invariant active modal powers.

		For the complex phase dynamics, every active modal magnitude is
		preserved even when its phase is nonzero.  Embedding these powers back
		through ``Q`` keeps the context width equal to ``dim`` so the existing
		eigenvalue network can be reused without architectural changes.
		"""
		actions = self.active_actions(x)
		action_embedding = self.S.Q.encode(
			actions.astype(self.S.Q.matrix.dtype)
		)
		return self.inactive_context(x) + action_embedding

	def action_invariant_context(self, x):
		"""Return separate inactive coordinates and active modal actions."""
		inactive = self.inactive_context(x)
		actions = self.active_actions(x).astype(inactive.dtype)
		return jnp.concatenate((inactive, actions), axis=-1)

	def spectral_context(self, x):
		if self.eigval_context_mode == "action_invariants":
			context = self.action_invariant_context(x)
		elif self.eigval_context_mode == "invariants":
			context = self.invariant_context(x)
		else:
			context = self.aggregation_fn(x)
			if self.eigval_context_mode == "inactive":
				context = self.inactive_coordinates(context)
		return self.S.eigvals(context)

	def __call__(self, x, t=1.0, spectral_context=None):
		"""Compute the action of the unitary matrix on a vector v, U @ v."""
		with jax.default_matmul_precision("highest"):
			x = jnp.expand_dims(x, 1) # add time dimension
			v_1 = self.R.encode(x)
			v_2 = self.S.Q.decode(v_1)
			eigvals = (
				self.spectral_context(x.squeeze(1))
				if spectral_context is None
				else spectral_context
			)
			v_3 = expm_multiply_batched(
				eigvals,
				v_2,
				t,
			)
			# Row convention: (v @ Q.T) @ L^{-1} = v @ (Q.T @ L^{-1}).
			# Solve for the rank basis vectors, not every spacetime point.
			# For a small vector batch the original association costs less.
			if v_3.size // v_3.shape[-1] > v_3.shape[-1]:
				delta = v_3 @ self.R.decode(self.S.Q.matrix.T)
			else:
				delta = self.R.decode(self.S.Q.encode(v_3))
			out = x + delta
			return self.dropout(out)

	def matrix(self, eigvals = None, t=1.0):
		with jax.default_matmul_precision("highest"):
			R = self.R.matrix.T
			I = jnp.eye(R.shape[0], dtype=R.dtype)
			R_inv = jax.lax.linalg.triangular_solve(R, I)
			Q = self.S.Q.matrix
			Q_inv = Q.T.conj()

			if eigvals is None:
				eigvals = jnp.zeros(self.S.num_eigvals, dtype=Q.real.dtype)

			return I + R_inv @ Q @ jnp.diag(jnp.exp(1j * eigvals * t)-1) @ Q_inv @ R
