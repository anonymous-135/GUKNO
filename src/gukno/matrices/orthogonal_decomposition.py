import jax
import jax.numpy as jnp
from flax import nnx
from flax.nnx import rnglib
from flax.nnx.nn import initializers

from gukno.utils.kernel_inits import get_kernel_init
from .skew_symmetric_decomposition import SkewSymmetricDecompositionMatrix
from .cholesky import CholeskyMatrix
from jax.lax.linalg import triangular_solve

default_kernel_init = get_kernel_init("orthogonal")
default_bias_init = initializers.zeros_init()
def expm(eigvals, Q, t=1.0):
    n, m = Q.shape
    Q_blocks = Q.reshape(n, m // 2, 2)                        # (n, m//2, 2)

    eigvals = t * eigvals

    cos_m1 = jnp.cos(eigvals)-1
    sin = jnp.sin(eigvals)
    R = jnp.stack([
        jnp.stack([cos_m1, sin], axis=-1),
        jnp.stack([-sin, cos_m1], axis=-1)
    ], axis=-2)                                             # (m//2, 2, 2)

    C = jnp.einsum('nij,ijk->nik', Q_blocks, R)
    return C.reshape(n, m)

def expm_multiply_batched(eigvals, x, t=1.0):
	"""
	eigvals: (m/2,) or (batch, m/2)
	x: (batch, ..., m)
	t: scalar, (T,)

	Returns:
		(batch, T, ..., m)
	"""

	m = x.shape[-1]
	num_batch_dims = x.ndim-2
	x_blocks = x.reshape(x.shape[:-1] + (m // 2, 2))   # (b, 1, ..., m//2, 2)
	a, b = x_blocks[..., 0], x_blocks[..., 1]      # (b, 1, ..., m//2)

	# Add batch dimension to eigvals if needed
	eigvals = jnp.expand_dims(jnp.atleast_2d(eigvals), tuple(range(1, num_batch_dims+1)))

	# Add batch dimension to t if needed
	t = jnp.expand_dims(jnp.atleast_2d(t), tuple(range(2, num_batch_dims+2)))

	# Multiply eigenvalues with time points
	lam_t = t * eigvals  # (batch, T, ..., m//2)

	# Exponentiate through 2x2 blocks
	cos_m1 = jnp.cos(lam_t) - 1
	sin = jnp.sin(lam_t)

	out_a = a * cos_m1 + b*sin
	out_b = -a * sin + b*cos_m1

	C_blocks = jnp.stack([out_a, out_b], axis=-1) # (batch, T, ..., m//2, 2)
	return C_blocks.reshape(*C_blocks.shape[:-2], m) # (batch, T, ..., m)

class Identity(nnx.Module):

	def __init__(self, dim):
		self.dim = dim
		self.encode = nnx.identity
		self.decode = nnx.identity

	@property
	def matrix(self):
		return jnp.eye(self.dim, dtype=jnp.float32)

class OrthogonalDecompositionMatrix(nnx.Module):
	# Defaults for models saved before these attributes existed.
	eigval_context_mode = "full"

	def __init__(
     	self, dim,
		rank = None,
     	*,
		eigval_network = None,
		gram_matrix = True,
		dtype =	 jnp.float32,
		param_dtype = jnp.float32,
		kernel_init = default_kernel_init,
		rngs,
		method = "cayley",
		dropout = 0.0,
		complex_weights = False,
		complex_input = False,
		spatial_dims = 1,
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
		aggregation_fn = None,
		):
		if eigval_context_mode not in {
			"full", "inactive", "invariants", "action_invariants"
		}:
			raise ValueError(
				"eigval_context_mode must be 'full', 'inactive', "
				"'invariants', or 'action_invariants'."
			)

		self.eigval_context_mode = eigval_context_mode
		action_dim = (dim if not rank else min(rank, dim)) // 2
		self.S = SkewSymmetricDecompositionMatrix(
			dim,
			rank,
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

		self.aggregation_fn = aggregation_fn or nnx.identity
		self.dropout = nnx.Dropout(dropout, rngs=rngs)

	def inactive_coordinates(self, x):
		"""Project observables onto the structural zero-generator subspace."""
		whitened = self.R.encode(x)
		active = self.S.Q.encode(self.S.Q.decode(whitened))
		return whitened - active

	def inactive_context(self, x):
		"""Aggregate a function latent and return its inactive coordinates."""
		return self.inactive_coordinates(self.aggregation_fn(x))

	def active_actions(self, x):
		"""Return aggregated squared radii of the active rotation blocks."""
		whitened = self.R.encode(x)
		modal = self.S.Q.decode(whitened)
		modal_pairs = modal.reshape(*modal.shape[:-1], -1, 2)
		return self.aggregation_fn(jnp.sum(modal_pairs**2, axis=-1))

	def invariant_context(self, x):
		"""Return inactive coordinates plus invariant rotation-block powers."""
		actions = self.active_actions(x)
		paired_actions = jnp.repeat(actions, 2, axis=-1)
		action_embedding = self.S.Q.encode(paired_actions)
		return self.inactive_context(x) + action_embedding

	def action_invariant_context(self, x):
		"""Return separate inactive coordinates and rotation-block actions."""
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
			v_4 = self.S.Q.encode(v_3)
			out = x + self.R.decode(v_4)
			return self.dropout(out)

	def matrix(self, eigvals = None, t=1.0):
		with jax.default_matmul_precision("highest"):
			R = self.R.matrix.T
			I = jnp.eye(R.shape[0], dtype=R.dtype)
			#R_inv = jax.lax.linalg.triangular_solve(R, I)
			Q = self.S.Q.matrix
			Q_inv = Q.T

			if eigvals is None:
				eigvals = jnp.zeros(self.S.num_eigvals, dtype=Q.dtype)

			return I + triangular_solve(
				R,
				I,
				lower=False,
				left_side = True,
			) @ expm(eigvals, Q, t) @ Q_inv @ R
