from flax import nnx
import jax
import numpy as np
import jax.numpy as jnp

class SinusoidalEmbedding(nnx.Module):
    """
    Sinusoidal Embedding Grid Module

    Combines sinusoidal embeddings with positional encoding for multi-dimensional grids.
    Applies sinusoidal embeddings to each spatial dimension and concatenates them.

    Attributes
    ----------
    dims : int
        Number of spatial dimensions (e.g., 2 for 2D, 3 for 3D).
    num_frequencies : int
        Number of frequency levels (L) for the embedding.
    embedding_type : str or None
        Type of embedding - "nerf" for NeRF-style or None for basic sinusoidal.
    modulation_type : str
        Type of constant parameter modulation - "amplitude" or "frequency".
    domain : list[list[float]]
        List of pairs [start, end] defining the domain boundaries for each dimension.
        Default is [[0, 2*π]] for all dimensions.
    """

    def __init__(
        self,
        dims: int = 2,
        num_frequencies: int = 2,
        embedding_type: str | None = "nerf",
        modulation_type: str = "amplitude",
    ):
        """
        Initialize SinusoidalEmbeddingGrid.

        Args:
            dims: Number of spatial dimensions.
            num_frequencies: Number of frequency levels.
            embedding_type: "nerf" or None for embedding style.
            modulation_type: "amplitude" or "frequency" for modulation.
        """
        if modulation_type == "frequency":
            raise NotImplementedError
        self.dims = dims
        self.num_frequencies = num_frequencies
        self.embedding_type = embedding_type
        self.modulation_type = modulation_type

        self.domain = [[0, 2 * jnp.pi] for _ in range(dims)]

    def _basic_embedding_base(self, x):
        """
        Basic sinusoidal embedding.

        Args:
            x: Input coordinates of shape (..., 1)

        Returns:
            Embedding of shape (..., 2*num_frequencies)
        """
        angles = x * jnp.arange(1, self.num_frequencies + 1)
        embedding = jnp.concatenate([jnp.sin(angles), jnp.cos(angles)], axis=-1)  # (..., 2L)
        return embedding

    def _nerf_embedding_base(self, x):
        """
        NeRF-style sinusoidal embedding using powers of 2 frequencies.

        For each frequency level k in [0, num_frequencies), uses frequencies 2^k * π:
        g(x)_{2k} = sin(2^k * π * x)
        g(x)_{2k+1} = cos(2^k * π * x)

        Args:
            x: Input coordinates of shape (..., 1)

        Returns:
            NeRF-style embedding of shape (..., 2*num_frequencies)
        """
        angles = x * (2.0 ** jnp.arange(self.num_frequencies))  # (..., L)
        embedding = jnp.concatenate([jnp.sin(angles), jnp.cos(angles)], axis=-1)  # (..., 2L)
        return embedding

    def _apply_frequency_modulation(self, x, constant, use_nerf=False):
        """
        Apply frequency modulation: g(m * x)

        Args:
            x: Input coordinates of shape (..., 1)
            constant: Scalar parameter to modulate frequency
            use_nerf: Whether to use NeRF-style embedding

        Returns:
            Frequency-modulated embedding
        """
        x_modulated = x * constant
        if use_nerf:
            return self._nerf_embedding_base(x_modulated)
        else:
            return self._basic_embedding_base(x_modulated)

    def _embed_coordinate(self, coord, constant=None):
        """
        Apply sinusoidal embedding to a single coordinate.

        Args:
            coord: Coordinate array of shape (...,)
            constant: Optional scalar parameter for modulation

        Returns:
            Embedded coordinate of shape (..., 2*num_frequencies)
        """
        # Reshape to (..., 1) for embedding
        coord = coord[..., jnp.newaxis]

        if constant is not None and self.modulation_type == "frequency":
                return self._apply_frequency_modulation(coord, constant, use_nerf=(self.embedding_type == "nerf"))

        if self.embedding_type == "nerf":
            embedding = self._nerf_embedding_base(coord)
        else:
            embedding = self._basic_embedding_base(coord)

        # Apply modulation if constant is provided
        if constant is not None and self.modulation_type == "amplitude":
                embedding = embedding * constant

        return embedding

    def grid(self, resolution: tuple[int, ...], constant=None) -> jnp.ndarray:
        """
        Generate grid for given resolution with sinusoidal embeddings.

        Args:
            resolution: Tuple of integers specifying resolution for each dimension.
            constant: Optional scalar parameter for modulation.

        Returns:
            Grid array of shape (*resolution, dims*2*num_frequencies)
        """
        # Create coordinate arrays for each dimension
        meshgrids = jnp.meshgrid(
            *[jnp.linspace(0, 2*jnp.pi, resolution[i], endpoint=False)
              for i in range(self.dims)],
            indexing='ij'
        )

        # Stack to shape (*resolution, dims)
        coordinates = jnp.stack(meshgrids, axis=-1)

        grid = jax.vmap(lambda dim_idx: self._embed_coordinate(coordinates[..., dim_idx], constant), in_axes=0, out_axes=-2)(np.arange(self.dims))
        grid = grid.reshape(coordinates.shape[:-1] + (-1,))
        return grid

    def add_grid(self, u: jnp.ndarray, grid: jnp.ndarray) -> jnp.ndarray:
        """
        Add grid (positional encoding) to the input function u.

        Args:
            u: Input tensor of shape (*spatial_dims, channels)
            grid: Grid encoding of shape (*spatial_dims, embedding_dim)

        Returns:
            Concatenated tensor of shape (*spatial_dims, channels + embedding_dim)
        """
        grid = jnp.broadcast_to(grid, u.shape[:-1] + grid.shape[-1:])
        return jnp.concatenate([u, grid], axis=-1)

    def __call__(self, u, resolution=None) -> jnp.ndarray:
        """
        Apply sinusoidal positional encoding in one of two modes.

        Mode 1 (Spatial Input): u is a spatial tensor
            Args:
                u: Input tensor of shape (*spatial_dims, channels)
                resolution: None (not used)
            Returns:
                Encoded tensor of shape (*spatial_dims, channels + dims*2*num_frequencies)

        Mode 2 (Constant Parameters): u is a collection of constant scalars
            Args:
                u: Constant parameters of shape (batch_size, vec)
                resolution: Tuple of integers specifying resolution for each dimension
            Returns:
                Embedding grid of shape (batch_size, *resolution, vec*dims*2*num_frequencies)
        """
        if resolution is not None:
            # Mode 2: u contains constant parameters, resolution specifies grid size
            return self._forward_with_constants_vmap(u, resolution)
        else:
            # Mode 1: u is spatial tensor, generate grid at same resolution (current behavior)
            grid_resolution = u.shape[-self.dims-1:-1]
            grid = self.grid(grid_resolution, constant=None)
            return self.add_grid(u, grid)

    def _forward_with_constants_vmap(self, constants: jnp.ndarray, resolution: tuple) -> jnp.ndarray:
        """
        Apply embedding to constant parameters using vmap for efficiency.

        Args:
            constants: Tensor of shape (batch_size, vec) containing constant scalars
            resolution: Tuple of integers specifying resolution for each spatial dimension

        Returns:
            Tensor of shape (batch_size, *resolution, vec*dims*2*num_frequencies)
        """

        if self.modulation_type == "amplitude":
            num_batch_dims = constants.ndim - 1
            base_grid = self.grid(resolution, constant=None)
            grids_computed = jnp.expand_dims(base_grid, tuple(range(num_batch_dims)) + (-2,)) * jnp.expand_dims(constants, tuple(range(num_batch_dims, num_batch_dims + self.dims)) + (-1,))  # (batch_size, *resolution, vec, dims*2*num_frequencies)
            return grids_computed.reshape(grids_computed.shape[:-2] + (-1,))

        elif self.modulation_type == "frequency":
            tmp = nnx.vmap(nnx.vmap(lambda c : self.grid(resolution, c), out_axes = -1))(constants)
            return tmp.reshape(tmp.shape[:-2] + (-1,))
        else:
            raise ValueError(f"Unknown modulation_type: {self.modulation_type}")