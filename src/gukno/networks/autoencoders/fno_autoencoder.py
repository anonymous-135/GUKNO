from flax import nnx
from gukno.networks.autoencoders.functional import Functional
from gukno.utils.complex_real_conversion import complex_to_real, real_to_complex
from gukno.networks.backbones.fno import FNO

from gukno.networks.embeddings import SinusoidalEmbedding as Grid
from gukno.utils.kernel_inits import get_kernel_init

default_kernel_init = get_kernel_init("orthogonal")


class _Encoder(nnx.Module):
    def __init__(
        self,
        *,
        pos_emb,
        fno_encoder,
        functional,
        convert_complex_to_real,
    ):
        self.pos_emb = pos_emb
        self.fno_encoder = fno_encoder
        self.functional = functional
        self.convert_complex_to_real = convert_complex_to_real

    def __call__(self, u):
        if self.convert_complex_to_real:
            u = complex_to_real(u)
        u = self.pos_emb(u)
        u = self.fno_encoder(u)
        return self.functional.function(u)

    def encode(self, u):
        return self(u)


class FNOAutoencoder(nnx.Module):
    """FNO encoder and decoder; not invertible, so it needs a reconstruction loss."""

    def __init__(
        self,
        spatial_dims=1,  # spatial dimensions of the input data
        channels=1,  # number of channels in the input data
        latent_dim=128,
        complex_weights=False,  # whether the network should use complex weights, like a CVNN
        complex_latent=False,  # whether the latent space is complex-valued
        complex_valued=False,  # whether the input/output space is complex-valued
        convert_complex_to_real=False,  # whether to treat complex data as real by stacking real and imaginary parts along the channel dimension
        encoder_args={},  # custom arguments dict for the encoder FNO
        decoder_args={},  # custom arguments dict for the decoder FNO
        positional_encoding_args={},  # custom arguments dict for the positional encoding
        functional_args={},  # custom arguments dict for the kernel functionals
        kernel_init=default_kernel_init,
        *,
        rngs,
    ):
        complex_valued = complex_valued and not convert_complex_to_real

        self.pos_emb = Grid(spatial_dims, **positional_encoding_args)
        positional_encoding_dim = (
            spatial_dims * 2 * self.pos_emb.num_frequencies
        )

        fno_encoder_in_channels = (
            channels * (2 if convert_complex_to_real else 1) + positional_encoding_dim
        )

        fno_decoder_in_channels = latent_dim + positional_encoding_dim

        fno_decoder_out_channels = channels * (2 if convert_complex_to_real else 1)

        self.fno_encoder = FNO(
            fno_encoder_in_channels,
            latent_dim,
            spatial_dims=spatial_dims,
            **encoder_args,
            complex_weights=complex_latent or complex_valued,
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
            complex_weights=complex_latent or complex_valued,
            complex_input=complex_latent,
            complex_output=complex_valued,
            rngs=rngs,
            kernel_init=kernel_init,
        )

        functional_args = dict(functional_args)
        functional_args.setdefault("aggregation_type", "mean")
        functional_args.setdefault("kernel_type", "linear")
        functional_args.setdefault("kernel_channels", latent_dim)
        functional_args.setdefault("num_frequencies", 8)
        if functional_args["kernel_channels"] != latent_dim:
            raise ValueError(
                "Functional encoder kernel_channels must equal latent_dim for "
                "channel-wise coordinate kernels."
            )
        self.functional = Functional(
            spatial_dims=spatial_dims,
            **functional_args,
            rngs=rngs,
            complex_weights=complex_latent or complex_valued,
            complex_input=complex_latent,
            complex_output=complex_latent,
        )

        self.convert_complex_to_real = convert_complex_to_real

        self.spatial_dims = spatial_dims
        self.spatial_axes = tuple(range(-self.spatial_dims - 1, -1))

    @property
    def encoder(self):
        return _Encoder(
            pos_emb=self.pos_emb,
            fno_encoder=self.fno_encoder,
            functional=self.functional,
            convert_complex_to_real=self.convert_complex_to_real,
        )

    def encode(self, u):
        if self.convert_complex_to_real:
            u = complex_to_real(u)
        u = self.pos_emb(u)
        u = self.fno_encoder(u)
        return self.functional.function(u)

    def decode(self, u, resolution=None):
        u = self.pos_emb(u, resolution)
        u = self.fno_decoder(u)
        if self.convert_complex_to_real:
            u = real_to_complex(u)
        return u

    def __call__(self, u):
        return self.decode(self.encode(u))
