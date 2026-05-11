import jax
import jax.numpy as jnp



# ============================================================
# CONFIGURATION
# ============================================================

class TruncatedFourierICConfig:
    def __init__(
        self,
        grid_shape=256,           # int (1D) or tuple for multi-D
        domain_length=2 * jnp.pi, # scalar or tuple matching grid_shape
        batch_size=1,             # number of samples to generate
        dtype=jnp.float32,        # complex or real floating output dtype
        cutoff=5,                  # maximum Fourier mode index K
        max_abs=1.0,              # target max absolute amplitude
    ):
        self.grid_shape = self._as_tuple(grid_shape)
        self.ndim = len(self.grid_shape)
        self.domain_length = self._broadcast_to_ndim(domain_length, self.ndim)
        self.batch_size = batch_size
        self.dtype = jnp.dtype(dtype)
        self.cutoff = int(cutoff)
        self.max_abs = float(max_abs)

    @staticmethod
    def _as_tuple(value):
        if isinstance(value, int):
            return (int(value),)
        if isinstance(value, tuple):
            return tuple(int(v) for v in value)
        if isinstance(value, list):
            return tuple(int(v) for v in value)
        raise ValueError("grid_shape must be an int or a tuple/list of ints")

    @staticmethod
    def _broadcast_to_ndim(value, ndim):
        if isinstance(value, (int, float)):
            return tuple(float(value) for _ in range(ndim))
        if isinstance(value, tuple):
            if len(value) != ndim:
                raise ValueError("domain_length tuple must match grid_shape dimensions")
            return tuple(float(v) for v in value)
        if isinstance(value, list):
            if len(value) != ndim:
                raise ValueError("domain_length list must match grid_shape dimensions")
            return tuple(float(v) for v in value)
        raise ValueError("domain_length must be a scalar or a tuple/list")


# ============================================================
# SAMPLER CLASS
# ============================================================

class TruncatedFourierICSampler:
    def __init__(self, config: TruncatedFourierICConfig):
        self.cfg = config

        self.grid_shape = config.grid_shape
        self.ndim = config.ndim
        self.domain_length = config.domain_length
        self.dtype = config.dtype
        self.cutoff = config.cutoff
        self.max_abs = config.max_abs

        if jnp.issubdtype(self.dtype, jnp.complexfloating):
            self.real_dtype = jnp.float32 if self.dtype == jnp.complex64 else jnp.float64
        elif jnp.issubdtype(self.dtype, jnp.floating):
            self.real_dtype = self.dtype
        else:
            raise ValueError("dtype must be a real or complex floating dtype")

        # Spatial axes for each dimension.
        self.axes = tuple(
            jnp.linspace(0.0, self.domain_length[d], self.grid_shape[d], endpoint=False, dtype=self.real_dtype)
            for d in range(self.ndim)
        )

        # Returns x for 1D, and (x, y, ...) tuple for multi-D.
        self.x = self.axes[0] if self.ndim == 1 else self.axes

        self.dx_axes = tuple(self.domain_length[d] / self.grid_shape[d] for d in range(self.ndim))
        self.dx = self.dx_axes[0] if self.ndim == 1 else self.dx_axes
        self.cell_volume = jnp.prod(jnp.array(self.dx_axes, dtype=self.real_dtype))

        # Build all mode vectors m in {0, ..., K}^ndim excluding m = 0.
        mode_axes = [jnp.arange(self.cutoff + 1, dtype=self.real_dtype) for _ in range(self.ndim)]
        mode_mesh = jnp.meshgrid(*mode_axes, indexing="ij")
        modes = jnp.stack([m.reshape(-1) for m in mode_mesh], axis=1)
        nonzero = jnp.any(modes != 0, axis=1)
        self.modes = modes[nonzero]
        self.num_modes = int(self.modes.shape[0])

        # Precompute phase tensor: phase[m, ...] = 2*pi*sum_d m_d*x_d/L_d.
        coord_mesh = jnp.meshgrid(*self.axes, indexing="ij")
        coords = jnp.stack(coord_mesh, axis=0)
        inv_lengths = 1.0 / jnp.array(self.domain_length, dtype=self.real_dtype)
        scaled_modes = self.modes * inv_lengths
        self.phase = 2.0 * jnp.pi * jnp.tensordot(scaled_modes, coords, axes=([1], [0]))

    # --------------------------------------------------------
    # Single sample
    # --------------------------------------------------------
    def sample(self, key):
        def _sample_series(key_offset, key_a, key_b):
            offset = jax.random.uniform(key_offset, (), minval=-0.5, maxval=0.5, dtype=self.real_dtype)
            a = jax.random.uniform(key_a, (self.num_modes,), minval=-1.0, maxval=1.0, dtype=self.real_dtype)
            b = jax.random.uniform(key_b, (self.num_modes,), minval=-1.0, maxval=1.0, dtype=self.real_dtype)
            sin_sum = jnp.tensordot(a, jnp.sin(self.phase), axes=1)
            cos_sum = jnp.tensordot(b, jnp.cos(self.phase), axes=1)
            return offset + sin_sum + cos_sum

        if jnp.issubdtype(self.dtype, jnp.complexfloating):
            key_or, key_ar, key_br, key_oi, key_ai, key_bi = jax.random.split(key, 6)
            u_real = _sample_series(key_or, key_ar, key_br)
            u_imag = _sample_series(key_oi, key_ai, key_bi)
            u0 = u_real + 1j * u_imag
        else:
            key_o, key_a, key_b = jax.random.split(key, 3)
            u0 = _sample_series(key_o, key_a, key_b)

        current_max = jnp.max(jnp.abs(u0))
        scale = jnp.where(current_max > self.max_abs, self.max_abs / current_max, 1.0)
        u0 = u0 * scale

        return self.x, u0.astype(self.dtype)

    # --------------------------------------------------------
    # Batch sampling
    # --------------------------------------------------------
    def sample_batch(self, key):
        keys = jax.random.split(key, self.cfg.batch_size)

        def _sample(k):
            _, u = self.sample(k)
            return u

        u_batch = jax.vmap(_sample)(keys)

        return self.x, u_batch
