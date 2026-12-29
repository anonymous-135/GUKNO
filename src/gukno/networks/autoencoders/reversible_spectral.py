"""Learned Fourier lift and pointwise coupling control for 1-D periodic fields."""

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from .fourier_frame import fourier_band_index


class LearnedFourierFrame(nnx.Module):
    """Unit analysis vector per band and input channel; synthesis is its adjoint.

    Input channels occupy disjoint fibers, so the columns remain orthogonal
    for any weights. Pinning one coefficient to one avoids normalizing a
    possibly zero vector. Zero trainable weights recover FourierFrame exactly.
    """

    def __init__(self, d_in, d_out, *, bands, param_dtype):
        self.signed = jnp.issubdtype(param_dtype, jnp.complexfloating)
        fourier_band_index(1, bands, self.signed)
        self.d_in, self.d_out, self.bands = d_in, d_out, bands
        self.width = d_out // d_in
        if self.width < max(2, bands):
            raise ValueError(
                "Learned frame needs at least one fiber coordinate per band."
            )
        self.tangent = nnx.Param(jnp.zeros((bands, self.width - 1, d_in), param_dtype))

    def _directions(self, n):
        # Rotate the pinned coordinate of each fiber into its original band slot.
        head = jnp.ones((self.bands, 1, self.d_in), self.tangent[...].dtype)
        raw = jnp.concatenate((head, self.tangent[...]), axis=1)
        ix = (
            np.arange(self.width)[None, :] - np.arange(self.bands)[:, None]
        ) % self.width
        v = raw[np.arange(self.bands)[:, None], ix]
        unit = v / jnp.sqrt(jnp.sum(jnp.abs(v) ** 2, axis=1, keepdims=True))
        return unit[fourier_band_index(n, self.bands, self.signed)]

    def encode(self, x):
        v = self._directions(x.shape[-2])
        z = jnp.fft.ifft(jnp.fft.fft(x, axis=-2)[..., None, :] * v, axis=-3)
        z = z.reshape(*x.shape[:-1], -1)
        if not self.signed and not jnp.iscomplexobj(x):
            z = z.real
        return jnp.pad(z, [(0, 0)] * (z.ndim - 1) + [(0, self.d_out - z.shape[-1])])

    def decode(self, z):
        v = self._directions(z.shape[-2])
        y = z[..., : self.width * self.d_in].reshape(
            *z.shape[:-1], self.width, self.d_in
        )
        x = jnp.fft.ifft((jnp.fft.fft(y, axis=-3) * v.conj()).sum(axis=-2), axis=-2)
        return x if self.signed or jnp.iscomplexobj(z) else x.real


class PointwiseConditioner(nnx.Module):
    """Control for the extra complex weights in CrossBandConditioner."""

    def __init__(self, base, channels, *, bands, width, input_rms, param_dtype, rngs, spatial_dims=1):
        self.base, self.input_rms = base, input_rms
        if width < 1 or input_rms <= 0:
            raise ValueError("Pointwise control needs positive width and input RMS.")
        # Cross-band branch: 3*C*w + 2*bands*w. Ordinary MLP: 2*C*h.
        h = max(1, round(width * (3 * channels + 2 * bands) / (2 * channels)))
        opts = dict(use_bias=False, param_dtype=param_dtype, rngs=rngs)
        self.hidden = nnx.Linear(channels, h, **opts)
        self.output = nnx.Linear(h, channels, **opts)
        self.output.kernel[...] *= 0.1

    def __call__(self, x):
        h = self.hidden(x / self.input_rms)
        h = (
            jax.nn.gelu(h.real) + 1j * jax.nn.gelu(h.imag)
            if jnp.iscomplexobj(h)
            else jax.nn.gelu(h)
        )
        return self.base(x) + self.input_rms * self.output(h)
