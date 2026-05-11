from sklearn.metrics.pairwise import kernel_metrics
from joblib.testing import param
from flax import nnx
import jax
import jax.numpy as jnp
from gukno.networks.siren import Siren
from gukno.networks.mlp import MLP

# from gukno.networks.positional_encoding import PositionalEncoding
from gukno.networks.embeddings import SinusoidalEmbedding as Grid
from gukno.utils.kernel_inits import get_kernel_init

default_kernel_init = get_kernel_init("orthogonal")

class Functional(nnx.Module):
    def __init__(
        self,
        spatial_dims: int = 1,
        hidden_dim: int = 128,
        num_layers: int = 2,
        num_frequencies: int = 16,  # frequencies used in the spatial embedding, (sin(x), cos(x), sin(2x), cos(2x)), etc.
        kernel_channels = 64,
        network_type: str = "siren",
        kernel_type: str = "linear",  # "identity", "linear", or "nonlinear"
        aggregation_type="mean",
        complex_weights=False,
        complex_input=False,
        complex_output=False,
        *,
        rngs: nnx.Rngs,
    ):
        complex_weights = complex_input or complex_output or complex_weights
        input_dim = spatial_dims * num_frequencies * 2  # sin and cos for each frequency
        if kernel_type == "nonlinear":
            input_dim += 1
        if kernel_type != "identity":
            self.kernel = (
                Siren(
                    input_dim,
                    kernel_channels,
                    hidden_dim,
                    num_layers,
                    rngs=rngs,
                    complex_weights=complex_weights,
                    complex_input=complex_input,
                    complex_output=complex_output,
                )
                if network_type == "siren"
                else MLP(
                    input_dim,
                    kernel_channels,
                    hidden_dim,
                    num_layers,
                    rngs=rngs,
                    complex_weights=complex_weights,
                    complex_input=complex_input,
                    complex_output=complex_output,
                )
            )

        self.spatial_dims = spatial_dims
        self.spatial_axes = tuple(range(-spatial_dims - 1, -1))
        self.grid = Grid(
            spatial_dims,
            num_frequencies=num_frequencies,
        )
        self.kernel_type = kernel_type
        self.aggregation_type = aggregation_type

    def __call__(self, u):
        return self.aggregate(self.function(u))

    def aggregate(self, u):
        return u.mean(self.spatial_axes)

    def function(self, u):
        if self.kernel_type == "identity":
            return u

        resolution = u.shape[-self.spatial_dims - 1 : -1]
        grid = self.grid.grid(resolution)

        num_batch_dims = u.ndim - self.spatial_dims - 1

        if self.kernel_type == "nonlinear":
            grid = jnp.expand_dims(grid, tuple(range(num_batch_dims)))
            kernel_input = jnp.concatenate(jnp.broadcast_arrays(grid, u), axis=-1)
            kernel = self.kernel(kernel_input)
        else:
            kernel = self.kernel(grid)
            kernel = jnp.expand_dims(kernel, tuple(range(num_batch_dims))) #(1, 1, ny, nx, kernel_channels)

        integrand = kernel * u
        return integrand
