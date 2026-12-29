import jax
import jax.numpy as jnp
from jax import random
from flax import nnx
from flax.nnx.nn import initializers
from gukno.networks.backbones.mlp import MLP
from gukno.networks.backbones.siren import Siren
from gukno.utils.kernel_inits import get_kernel_init
from .stiefel import StiefelMatrix
from gukno.networks.backbones.fno import FNO

default_kernel_init = get_kernel_init("orthogonal")
default_bias_init = initializers.zeros_init()

def mat_multiply(eigvals, Q):
	n, m = Q.shape
	Q_blocks = Q.reshape(n, m // 2, 2)                        # (b, ..., m//2, 2)

	zeros = jnp.zeros_like(eigvals)
	R = jnp.stack([
		jnp.stack([zeros, eigvals], axis=-1),
		jnp.stack([-eigvals, zeros], axis=-1)
	], axis=-2)

	C = jnp.einsum('nij,ijk->nik', Q_blocks, R)#.reshape(*t.shape, *x_shape[1:]) # (b, T, m)
	return C.reshape(n, m)

class SimpleEigvalNetwork(nnx.Module):
    def __init__(
        self,
        out_channels,
        *,
        rngs,
    ):
        self.eigvals = nnx.Param(
            random.uniform(
                rngs.params(), (out_channels,), minval=-jnp.pi, maxval=jnp.pi
            )
        )

    def __call__(self, y):
        return self.eigvals[...]


class MLPEigvalNetwork(nnx.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        hidden_dim,
		num_layers=2,
        spatial_dims=1,
        *,
        rngs,
        complex_weights=False,
        complex_input=False,
        kernel_init=default_kernel_init,
        network_type="mlp",
        w0=30.0,
        w0_initial=30.0,
    ):

        network_cls = Siren if network_type == "siren" else MLP
        network_kwargs = {"kernel_init": kernel_init}
        if network_type == "siren":
            network_kwargs = {"w0": w0, "w0_initial": w0_initial}
        elif network_type != "mlp":
            raise ValueError("eigval_network_type must be 'mlp' or 'siren'.")

        self.mlp = network_cls(
            in_channels,
            out_channels,
            hidden_dim,
            num_layers,
            rngs=rngs,
            complex_weights=complex_weights,
            complex_input=complex_input,
            complex_output=False,
            **network_kwargs,
        )
        self.spatial_dims = spatial_dims

    def __call__(self, y):
        # Spatial aggregation is owned by the latent-state adapter and is
        # applied by OrthogonalDecompositionMatrix.spectral_context. Keeping
        # another reduction here removes batch axes for function latents,
        # and fails outright for 2D inputs after they have been pooled.
        eigvals = self.mlp(y)
        return eigvals

class SkewSymmetricDecompositionMatrix(nnx.Module):
	def __init__(
		self,
		dim: int,
		rank = None,  # If None, defaults to dim
		*,
		eigval_network = False,
		spatial_dims=1,
		num_layers=3,
		param_dtype = jnp.float32,
		kernel_init = default_kernel_init,
		rngs,
		method = "cayley",
		complex_weights = False,
		complex_input = False,
		eigval_network_type="mlp",
		eigval_w0=30.0,
		eigval_w0_initial=30.0,
		eigval_in_channels=None,
		stiefel_dense_parameterization=True,
	):

		rank = dim if not rank else min(rank, dim)
		self.num_eigvals = rank//2
		rank = self.num_eigvals * 2 # ensure it is even

		if eigval_network:
			self.eigvals = MLPEigvalNetwork(
				dim if eigval_in_channels is None else eigval_in_channels,
				self.num_eigvals,
				self.num_eigvals,
				num_layers = num_layers,
				spatial_dims=spatial_dims,
				rngs=rngs,
				complex_weights=complex_weights,
				complex_input=complex_input,
				kernel_init=kernel_init,
				network_type=eigval_network_type,
				w0=eigval_w0,
				w0_initial=eigval_w0_initial,
			)
		else:
			self.eigvals = SimpleEigvalNetwork(
				self.num_eigvals,
				rngs=rngs,
			)

		self.Q = StiefelMatrix(
			rank,
			dim,
			rngs=rngs,
			param_dtype=param_dtype,
			method=method,
			dense_parameterization=stiefel_dense_parameterization,
		)

	@property
	def matrix(self):
		"""
		Construct the full skew-symmetric matrix.
		Since the eigenvalues depend on the input, we here use dummy eigenvalues.
		"""
		Q = self.Q.matrix
		dummy_eigvals = jnp.zeros(self.num_eigvals, dtype=Q.dtype)
		return mat_multiply(dummy_eigvals, Q) @ Q.T

	@property
	def lower(self):
		"""Construct the lower triangular part of the matrix."""
		return jnp.tril(self.matrix, k=-1)
