"""One-dimensional periodic tight frames and cross-band observable features."""

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from gukno.networks.backbones.fno import FNO


def fourier_band_index(n, bands, signed):
    """Dyadic integer wavenumbers; the outermost bands include the Nyquist tail."""
    if bands < 2 or (signed and bands % 2):
        raise ValueError("Use at least two bands and an even count for signed bands.")
    k = np.arange(n)
    k = np.where(k <= (n - 1) // 2, k, k - n)
    count = bands // 2 if signed else bands
    # 0..1, 2..3, 4..7, 8+ for each sign with eight signed bands.
    shell = np.minimum(np.floor(np.log2(np.maximum(abs(k), 1))).astype(int), count - 1)
    return jnp.asarray(shell + ((k < 0) * count if signed else 0))


def fourier_shell_index(shape, bands, signed):
    """Dyadic radial shells of the integer wavevector on an n-D periodic grid.

    The shell of ``k`` is ``floor(log2(max(|k|, 1)))``, capped at the last band.
    Signed bands also split by half-space: ``k`` is negative when its first
    nonzero component is. In 1D this is exactly ``fourier_band_index``.
    """
    if bands < 2 or (signed and bands % 2):
        raise ValueError("Use at least two bands and an even count for signed bands.")
    axes = [np.where(np.arange(n) <= (n - 1) // 2, np.arange(n), np.arange(n) - n) for n in shape]
    k = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    count = bands // 2 if signed else bands
    radius = np.sqrt((k.astype(float) ** 2).sum(-1))
    shell = np.minimum(np.floor(np.log2(np.maximum(radius, 1))).astype(int), count - 1)
    if not signed:
        return jnp.asarray(shell)
    nonzero = k != 0
    first = np.take_along_axis(k, np.argmax(nonzero, axis=-1)[..., None], axis=-1)[..., 0]
    return jnp.asarray(shell + (first < 0) * count)


class FourierFrame(nnx.Module):
    """Disjoint Fourier masks, followed by padding. Synthesis is the adjoint."""

    def __init__(self, d_in, d_out, *, bands, signed):
        fourier_band_index(1, bands, signed)  # validate even on construction
        if d_in * bands > d_out:
            raise ValueError("Fourier frame requires input_channels * bands <= latent_dim.")
        self.d_in, self.d_out = d_in, d_out
        self.bands, self.signed = bands, signed

    def _mask(self, n):
        return fourier_band_index(n, self.bands, self.signed)[:, None] == jnp.arange(self.bands)

    def encode(self, x):
        n = x.shape[-2]
        spectrum = jnp.fft.fft(x, axis=-2)[..., :, None, :]
        split = spectrum * self._mask(n)[..., None]
        y = jnp.fft.ifft(split, axis=-3).reshape(*x.shape[:-1], -1)
        if not self.signed and not jnp.iscomplexobj(x):
            y = y.real
        return jnp.pad(y, [(0, 0)] * (y.ndim - 1) + [(0, self.d_out - y.shape[-1])])

    def decode(self, z):
        n = z.shape[-2]
        y = z[..., :self.bands * self.d_in].reshape(*z.shape[:-1], self.bands, self.d_in)
        coeff = jnp.fft.fft(y, axis=-3) * self._mask(n)[..., None]
        x = jnp.fft.ifft(coeff.sum(axis=-2), axis=-2)
        return x if self.signed or jnp.iscomplexobj(z) else x.real


class FourierGraphLift(nnx.Module):
    """E(u)=Au+(I-AA*)h(u); the nonlinear dictionary needs no inverse."""

    def __init__(self, frame, *, hidden_dim, modes, param_dtype, rngs, **network_args):
        self.frame = frame
        self.d_in, self.d_out = frame.d_in, frame.d_out
        self.network = FNO(self.d_in, self.d_out, hidden_dim, modes, 2, spatial_dims=1,
                           lifting="linear", projection="linear", param_dtype=param_dtype,
                           rngs=rngs, **network_args)
        self.network.projection.kernel.value *= 0.1

    def encode(self, x):
        h = self.network(x)
        return self.frame.encode(x) + (h - self.frame.encode(self.frame.decode(h)))

    def decode(self, z):
        return self.frame.decode(z)


class CrossBandConditioner(nnx.Module):
    """Add a low-rank, gated Fourier branch to the ordinary additive conditioner."""

    def __init__(self, base, channels, *, bands, width, input_rms, param_dtype, rngs, spatial_dims=1):
        self.base = base
        self.spatial_dims = spatial_dims
        self.signed = jnp.issubdtype(param_dtype, jnp.complexfloating)
        fourier_band_index(1, bands, self.signed)
        if input_rms <= 0 or width < 1:
            raise ValueError("Cross-band width and input RMS must be positive.")
        self.bands, self.input_rms = bands, input_rms
        self.analysis = nnx.Linear(channels, 2 * width, use_bias=False,
                                   param_dtype=param_dtype, rngs=rngs)
        # Independent learned responses for signal and gate, constant per band.
        self.response = nnx.Param(nnx.initializers.normal(1.0)(
            rngs.params(), (bands, 2 * width), param_dtype))
        self.output = nnx.Linear(width, channels, use_bias=False,
                                 param_dtype=param_dtype, rngs=rngs)
        self.output.kernel.value *= 0.1

    def __call__(self, x):
        p = self.analysis(x / self.input_rms)
        axes = tuple(range(-self.spatial_dims - 1, -1))
        shape = tuple(p.shape[a] for a in axes)
        # A one-hot product, not ``response[index]``: the same values, but the
        # gradient becomes a small matrix product instead of a scatter-add of
        # every grid point into a few bands, which serializes on atomics (42%
        # of a ZK update at 64x64 on the RTX 5090).
        table = self.response.value
        shells = jax.nn.one_hot(
            fourier_shell_index(shape, self.bands, self.signed), self.bands, dtype=table.dtype
        )
        response = jnp.einsum("...b,bc->...c", shells, table, precision="highest")
        h = jnp.fft.ifftn(jnp.fft.fftn(p, axes=axes) * response, axes=axes)
        if not self.signed:
            h = h.real
        signal, gate = jnp.split(h, 2, axis=-1)
        power = jnp.abs(gate) ** 2
        return self.base(x) + self.input_rms * self.output(signal * (power / (1 + power)))
