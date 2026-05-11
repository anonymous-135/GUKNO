import jax.numpy as jnp
from flax import nnx
from jax import random

class PositionalEncoding(nnx.Module):
    """
    Positional Encoding Module
    Adds positional encoding to the input tensor.

    Attributes
    ----------
    dims : int
        Number of spatial dimensions (e.g., 2 for 2D, 3 for 3D).
    periodic : bool
        If True, uses periodic encoding (sine and cosine functions).
        If False, uses linear encoding.
    domain : List[List[float]]
        List of pairs [start, end] defining the domain boundaries for each dimension.
        Default is [[0, 1]] * dims.
    endpoint : bool
        If True, the endpoint of the domain is included in the linspace.
    """
    def __init__(
        self,
        dims: int = 2,
        periodic: bool = True,
        domain: list[list[float]] | None = None,
        random_fourier_features: bool = False,
        num_fourier_features: int = 16,
        rngs: nnx.Rngs = nnx.Rngs(0)
        ):
        periodic = True
        self.dims = dims
        self.periodic = periodic
        if domain is None:
            self.domain = [[0, 1]] * dims
        else:
            self.domain = domain

        self.random_fourier_features = random_fourier_features
        self.num_fourier_features = num_fourier_features
        if random_fourier_features:
            self.B = nnx.Variable(random.normal(rngs(), (dims*(2 if periodic else 1), num_fourier_features), dtype=jnp.float32))

    def __call__(self, u: jnp.ndarray) -> jnp.ndarray:
        """
        Apply positional encoding to the input.
        """
        resolution = u.shape[-self.dims-1:-1]
        grid = self.grid(resolution)
        return self.add_grid(u, grid)

    def add_grid(self, u, grid):
        """
        Add grid to the input function u.
        """
        grid = jnp.broadcast_to(grid, u.shape[:-1] + grid.shape[-1:])
        return jnp.concatenate([u, grid], axis=-1)

    def grid(self, resolution: tuple[int, ...]) -> jnp.ndarray:
        """
        Generate grid for given resolution.
        output shape: (resolution[0], ..., resolution[-1], dims*(2 if periodic else 1)*(num_fourier_features if random_fourier_features else 1))
        """
        meshgrids = jnp.stack(
            jnp.meshgrid(*[jnp.linspace(
                self.domain[i][0],
                self.domain[i][1],
                resolution[i],
                endpoint=False) for i in range(self.dims)]),
            axis=-1
            )
        if self.periodic:
            meshgrids = jnp.concatenate(
                [jnp.sin(2 * jnp.pi * meshgrids),
                 jnp.cos(2 * jnp.pi * meshgrids)],
                 axis=-1
                 )
        if self.random_fourier_features:
            transformed_coordinates = 2 * jnp.pi * meshgrids @ self.B[...]
            meshgrids = jnp.concatenate(
                [jnp.sin(transformed_coordinates),
                 jnp.cos(transformed_coordinates)],
                 axis=-1
            )
        return meshgrids