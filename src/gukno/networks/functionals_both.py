from flax import nnx
import jax.numpy as jnp
from gukno.networks.functional import Functional
from gukno.utils.complex_real_conversion import complex_to_real, real_to_complex
from gukno.networks.fno import FNO

# from gukno.networks.positional_encoding import PositionalEncoding
from gukno.networks.embeddings import SinusoidalEmbedding as Grid
from gukno.utils.kernel_inits import get_kernel_init

default_kernel_init = get_kernel_init("orthogonal")


class FunctionalAutoencoder(nnx.Module):
    def __init__(
        self,
        spatial_dims=1,  # spatial dimensions of the input data
        channels=1,  # number of channels in the input data
        latent_dim=128,
        complex_weights=False,  # whether the network should use complex weights, like a CVNN
        complex_latent=False,  # whether the latent space is complex-valued
        complex_valued=False,  # whether the input/output space is complex-valued
        convert_complex_to_real=False,  # whether to treat complex data as real by stacking real and imaginary parts along the channel dimension
        linear_kernel_prop=0.5,  # proportion of the functionals using a linear kernel. The remaining (1-linear_kernel_prop) use a nonlinear kernel.
        fourier_modes=8,
        encoder_args={},  # custom arguments dict for the encoder FNO
        decoder_args={},  # custom arguments dict for the decoder FNO
        positional_encoding_args={},  # custom arguments dict for the positional encoding
        nonlinear_functional_args={},  # custom arguments dict for the nonlinear kernel functionals
        linear_functional_args={},  # custom arguments dict for the linear kernel functionals
        kernel_init=default_kernel_init,
        *,
        rngs,
    ):
        complex_valued = complex_valued and not convert_complex_to_real

        self.pos_emb = Grid(spatial_dims, **positional_encoding_args)
        positional_encoding_dim = spatial_dims * 2 * self.pos_emb.num_frequencies

        fno_encoder_in_channels = (
            channels * (2 if convert_complex_to_real else 1) + positional_encoding_dim
        )
        fno_encoder_out_channels = latent_dim  # - positional_encoding_dim

        fno_decoder_in_channels = (
            fno_encoder_out_channels
            + spatial_dims * 2 * self.pos_emb.num_frequencies
        )

        fno_decoder_out_channels = channels * (2 if convert_complex_to_real else 1)

        self.fno_encoder = FNO(
            fno_encoder_in_channels,
            fno_encoder_out_channels,
            spatial_dims=spatial_dims,
            **encoder_args,
            complex_weights=complex_weights,
            complex_input=complex_latent or complex_valued,
            complex_output=complex_latent or complex_valued,
            rngs=rngs,
            kernel_init=kernel_init,
        )

        self.fno_decoder = FNO(
            fno_decoder_in_channels,
            fno_decoder_out_channels,
            spatial_dims=spatial_dims,
            **decoder_args,
            complex_weights=complex_weights,
            complex_input=complex_latent,
            complex_output=complex_valued,
            rngs=rngs,
            kernel_init=kernel_init,
        )

        self.latent_channels = fno_encoder_out_channels
        self.fourier_modes = fourier_modes
        self.fourier_feature_modes = 2 * fourier_modes - 1

        self.convert_complex_to_real = convert_complex_to_real

        self.spatial_dims = spatial_dims
        self.spatial_axes = tuple(range(-2, -self.spatial_dims - 2, -1))

    def encode(self, u):
        if self.convert_complex_to_real:
            u = complex_to_real(u)
        u = self.pos_emb(u)
        u = self.fno_encoder(u)

        coeffs = jnp.fft.rfft(u, axis=-2)[..., : self.fourier_modes, :]
        coeffs = jnp.concatenate([coeffs.real, coeffs[..., 1:, :].imag], axis=-2)
        return coeffs, u

    def _inverse_fourier_projection(self, coeffs, spatial_resolution):
        n = spatial_resolution[0]
        real = coeffs[..., : self.fourier_modes, :]
        imag = jnp.concatenate(
            [jnp.zeros_like(real[..., :1, :]), coeffs[..., self.fourier_modes :, :]],
            axis=-2,
        )
        coeffs = real + 1j * imag
        full_shape = coeffs.shape[:-2] + (n // 2 + 1, coeffs.shape[-1])
        full_coeffs = jnp.zeros(full_shape, dtype=coeffs.dtype)
        full_coeffs = full_coeffs.at[..., : coeffs.shape[-2], :].set(coeffs)
        return jnp.fft.irfft(full_coeffs, n=n, axis=-2)

    def decode(self, coeffs, functions):
        spatial_resolution = functions.shape[-self.spatial_dims - 1 : -1]
        u = self._inverse_fourier_projection(coeffs, spatial_resolution) + functions
        u = self.pos_emb(u)
        u = self.fno_decoder(u)
        if self.convert_complex_to_real:
            u = real_to_complex(u)
        return u

    def __call__(self, u):
        return self.decode(*self.encode(u))
