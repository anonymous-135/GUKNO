from flax import nnx
import jax.numpy as jnp

from gukno.matrices.lu import LUDecomposition
from .fno import FNO
from gukno.matrices.injective import InjectiveMatrix
from math import prod
from gukno.utils.complex_real_conversion import complex_to_real, real_to_complex
from gukno.utils.soft_leaky_relu import soft_leaky_relu, soft_leaky_relu_inv

from jax.scipy.stats import multivariate_normal
from sklearn.gaussian_process.kernels import Matern


class ActNorm(nnx.Module):
    def __init__(self, dim, *, spatial_dims=1, param_dtype=jnp.float32):
        self.dim = dim
        self.spatial_dims = spatial_dims
        self.param_dtype = param_dtype

        self.bias = nnx.Param(jnp.zeros(dim, dtype=param_dtype))
        self.log_scale = nnx.Param(jnp.zeros(dim, dtype=param_dtype))

        self.initialized = True

    def _initialize(self, x):
        """Data-dependent initialization to output mean 0, std 1."""
        # Compute mean and std across batch and spatial dimensions for each channel
        mean = jnp.mean(x, axis=tuple(range(x.ndim - 1)))
        std = jnp.std(x, axis=tuple(range(x.ndim - 1))) + 1e-6

        # Compute scale so that output std = 1
        log_scale = self.clamp_inverse(jnp.log(1.0 / std))
        scale = jnp.exp(self.clamp(log_scale))

        # Compute bias so that output mean = 0
        bias = -mean * scale

        # Assign
        self.log_scale = nnx.Param(log_scale)
        self.bias = nnx.Param(bias)
        self.initialized = True

    def encode(self, x):
        log_scale = self.clamp(self.log_scale)
        scale = jnp.exp(log_scale)
        return x * scale + self.bias

    def encode_and_ldj(self, x, ldj):
        log_scale = self.clamp(self.log_scale)
        scale = jnp.exp(log_scale)

        x = x * scale + self.bias
        ldj += prod(x.shape[-self.spatial_dims - 1 : -1]) * jnp.sum(log_scale)
        return x, ldj

    def decode_and_ldj(self, y, ldj):
        log_scale = self.clamp(self.log_scale)
        y = (y - self.bias) * jnp.exp(-log_scale)
        ldj -= prod(y.shape[-self.spatial_dims - 1 : -1]) * jnp.sum(log_scale)
        return y, ldj

    def __call__(self, x):
        return self.encode(x)

    def decode(self, y):
        log_scale = self.clamp(self.log_scale)
        return (y - self.bias) * jnp.exp(-log_scale)

    def clamp(self, s, alpha=1.9):
        return 2 * alpha / jnp.pi * jnp.arctan(s / alpha)

    def clamp_inverse(self, y, alpha=1.9):
        return alpha * jnp.tan(y * jnp.pi / (2 * alpha))


class CouplingLayerAffine(nnx.Module):
    def __init__(self, d_out, hidden_dim=None, modes=16, *, rngs, **kwargs):

        assert d_out % 2 == 0, "Output dimension must be even"

        spatial_dims = kwargs.pop("spatial_dims", 1)
        self.scale_clamp = kwargs.pop("scale_clamp", 1.9)
        self.spatial_dims = spatial_dims
        hidden_dim = hidden_dim or d_out
        self.network = FNO(
            d_out // 2,
            d_out,
            hidden_dim,
            modes,
            1,
            spatial_dims=spatial_dims,
            rngs=rngs,
            lifting="linear",
            projection="linear",
            **kwargs,
        )

        self._initialize()
        self.initialized = True

    def _initialize(self):
        self.network.projection.bias.value = jnp.zeros_like(
            self.network.projection.bias.value
        )
        self.network.projection.kernel.value = jnp.zeros_like(
            self.network.projection.kernel.value
        )

    def encode(self, z):
        z1, z2 = self.split(z)

        log_scale, shift = jnp.split(self.network(z1), 2, axis=-1)
        log_scale = self.clamp(log_scale)
        scale = jnp.exp(log_scale)

        z2 = (z2 + shift) * scale

        z = self.merge(z1, z2)
        return z

    def decode(self, z):
        z1, z2 = self.split(z)
        log_scale, shift = jnp.split(self.network(z1), 2, axis=-1)
        log_scale = self.clamp(log_scale)
        scale_reciprocal = jnp.exp(-log_scale)

        z2 = z2 * scale_reciprocal - shift

        z = self.merge(z1, z2)
        return z

    def encode_and_ldj(self, z, ldj):
        z1, z2 = self.split(z)
        log_scale, shift = jnp.split(self.network(z1), 2, axis=-1)
        log_scale = self.clamp(log_scale)
        scale = jnp.exp(log_scale)

        z2 = (z2 + shift) * scale
        event_axes = tuple(
            range(log_scale.ndim - self.spatial_dims - 1, log_scale.ndim)
        )
        ldj += log_scale.sum(axis=event_axes)

        z = self.merge(z1, z2)
        return z, ldj

    def decode_and_ldj(self, z, ldj):
        z1, z2 = self.split(z)
        log_scale, shift = jnp.split(self.network(z1), 2, axis=-1)
        log_scale = self.clamp(log_scale)
        scale_reciprocal = jnp.exp(-log_scale)

        z2 = z2 * scale_reciprocal - shift
        event_axes = tuple(
            range(log_scale.ndim - self.spatial_dims - 1, log_scale.ndim)
        )
        ldj -= log_scale.sum(axis=event_axes)

        z = self.merge(z1, z2)
        return z, ldj

    def clamp(self, s):
        alpha = self.scale_clamp
        return 2 * alpha / jnp.pi * jnp.arctan(s / alpha)

    def split(self, z):
        return jnp.split(z, 2, axis=-1)

    def merge(self, z1, z2):
        return jnp.concatenate([z1, z2], axis=-1)


class CouplingLayerAdditive(nnx.Module):
    def __init__(self, d_out, hidden_dim=None, modes=16, *, rngs, **kwargs):

        assert d_out % 2 == 0, "Output dimension must be even"

        spatial_dims = kwargs.pop("spatial_dims", 1)
        kwargs.pop("scale_clamp", None)
        self.spatial_dims = spatial_dims
        hidden_dim = hidden_dim or d_out
        self.network = FNO(
            d_out // 2,
            d_out // 2,
            hidden_dim,
            modes,
            1,
            spatial_dims=spatial_dims,
            rngs=rngs,
            lifting="linear",
            projection="linear",
            **kwargs,
        )

        self._initialize()
        self.initialized = True

    def _initialize(self):
        self.network.projection.bias.value = jnp.zeros_like(
            self.network.projection.bias.value
        )
        self.network.projection.kernel.value = jnp.zeros_like(
            self.network.projection.kernel.value
        )

    def encode(self, z):
        z1, z2 = self.split(z)
        shift = self.network(z1)
        return self.merge(z1, z2 + shift)

    def decode(self, z):
        z1, z2 = self.split(z)
        shift = self.network(z1)
        return self.merge(z1, z2 - shift)

    def encode_and_ldj(self, z, ldj):
        return self.encode(z), ldj

    def decode_and_ldj(self, z, ldj):
        return self.decode(z), ldj

    def split(self, z):
        return jnp.split(z, 2, axis=-1)

    def merge(self, z1, z2):
        return jnp.concatenate([z1, z2], axis=-1)


class GlowBlock(nnx.Module):
    def __init__(self, dim, *, rngs, spatial_dims=1, coupling_type="affine", **kwargs):
        self.spatial_dims = spatial_dims
        self.act_norm = ActNorm(dim, spatial_dims=spatial_dims)
        self.lu = LUDecomposition(dim, rngs=rngs)
        coupling_layers = {
            "affine": CouplingLayerAffine,
            "additive": CouplingLayerAdditive,
        }
        if coupling_type not in coupling_layers:
            raise ValueError("coupling_type must be 'affine' or 'additive'.")
        self.coupling = coupling_layers[coupling_type](
            dim, rngs=rngs, spatial_dims=spatial_dims, **kwargs
        )

    def encode(self, x):
        x = self.act_norm.encode(x)
        x = self.lu.encode(x)
        x = self.coupling.encode(x)
        return x

    def encode_and_ldj(self, x, ldj):
        x, ldj = self.act_norm.encode_and_ldj(x, ldj)
        x, ldj = self.lu.encode_and_ldj(x, ldj, spatial_dims=self.spatial_dims)
        x, ldj = self.coupling.encode_and_ldj(x, ldj)
        return x, ldj

    def decode(self, y):
        y = self.coupling.decode(y)
        y = self.lu.decode(y)
        y = self.act_norm.decode(y)
        return y

    def decode_and_ldj(self, y, ldj):
        y, ldj = self.coupling.decode_and_ldj(y, ldj)
        y, ldj = self.lu.decode_and_ldj(y, ldj, spatial_dims=self.spatial_dims)
        y, ldj = self.act_norm.decode_and_ldj(y, ldj)
        return y, ldj


class SoftLeakyReluTransform(nnx.Module):
    """Elementwise invertible activation for use between Glow blocks."""

    def __init__(self, alpha=0.3, *, spatial_dims=1):
        self.alpha = alpha
        self.spatial_dims = spatial_dims

    def _derivative(self, x):
        a = 0.25 * (1.0 - self.alpha)
        b = 0.5 * (1.0 + self.alpha)
        return jnp.where(x < -1.0, self.alpha, jnp.where(x > 1.0, 1.0, 2.0 * a * x + b))

    def _event_axes(self, x):
        return tuple(range(x.ndim - self.spatial_dims - 1, x.ndim))

    def encode(self, x):
        return soft_leaky_relu(x, alpha=self.alpha)

    def encode_and_ldj(self, x, ldj):
        y = self.encode(x)
        ldj += jnp.log(self._derivative(x)).sum(axis=self._event_axes(x))
        return y, ldj

    def decode(self, y):
        return soft_leaky_relu_inv(y, alpha=self.alpha)

    def decode_and_ldj(self, y, ldj):
        x = self.decode(y)
        ldj -= jnp.log(self._derivative(x)).sum(axis=self._event_axes(x))
        return x, ldj


class Glow(nnx.Module):
    """Normalizing Flow as a stack of invertible coupling layers."""

    def __init__(
        self,
        d_in,
        d_out,
        num_layers,
        *,
        rngs,
        resolution=(64, 64),
        inter_block_activation=None,
        inter_block_activation_alpha=0.3,
        coupling_type="affine",
        **kwargs,
    ):

        self.lift_project = InjectiveMatrix(d_in, d_out, rngs=rngs)
        self.num_spatial_dims = len(resolution)
        self.dim = prod(resolution)
        coupling_spatial_dims = kwargs.pop("spatial_dims", self.num_spatial_dims)
        if coupling_spatial_dims != self.num_spatial_dims:
            raise ValueError("Glow spatial_dims must match the length of resolution.")

        self.blocks = nnx.List(
            [
                GlowBlock(
                    d_out,
                    rngs=rngs,
                    spatial_dims=coupling_spatial_dims,
                    coupling_type=coupling_type,
                    **kwargs,
                )
                for _ in range(num_layers)
            ]
        )
        if inter_block_activation not in {None, "none", "soft_leaky_relu"}:
            raise ValueError(
                "inter_block_activation must be None, 'none', or 'soft_leaky_relu'."
            )
        self.activations = nnx.List(
            [
                SoftLeakyReluTransform(
                    alpha=inter_block_activation_alpha,
                    spatial_dims=coupling_spatial_dims,
                )
                for _ in range(max(num_layers - 1, 0))
            ]
            if inter_block_activation == "soft_leaky_relu"
            else []
        )

        # base distribution parameters
        length_scale = 1.0
        nu = 1.5

        # Create the Matérn kernel
        self.mean = nnx.Variable(jnp.zeros(self.dim))
        kernel = 1.0 * Matern(length_scale=length_scale, nu=nu)
        self.cov = nnx.Variable(jnp.array(kernel(jnp.arange(self.dim).reshape(-1, 1))))

    def encode(self, v):
        v = self.lift_project.encode(v)
        for idx, block in enumerate(self.blocks):
            v = block.encode(v)
            if idx < len(self.activations):
                v = self.activations[idx].encode(v)
        return v

    def decode(self, z):
        for idx in reversed(range(len(self.blocks))):
            block = self.blocks[idx]
            if idx < len(self.activations):
                z = self.activations[idx].decode(z)
            z = block.decode(z)
        z = self.lift_project.decode(z)
        return z

    def encode_and_ldj(self, v, ldj):
        ldj = self._ldj_like(v, ldj)
        v = self.lift_project.encode(v)
        for idx, block in enumerate(self.blocks):
            v, ldj = block.encode_and_ldj(v, ldj)
            if idx < len(self.activations):
                v, ldj = self.activations[idx].encode_and_ldj(v, ldj)
        return v, ldj

    def decode_and_ldj(self, z, ldj):
        ldj = self._ldj_like(z, ldj)
        for idx in reversed(range(len(self.blocks))):
            block = self.blocks[idx]
            if idx < len(self.activations):
                z, ldj = self.activations[idx].decode_and_ldj(z, ldj)
            z, ldj = block.decode_and_ldj(z, ldj)
        z = self.lift_project.decode(z)
        return z, ldj

    def _ldj_like(self, x, ldj):
        leading_shape = x.shape[: x.ndim - self.num_spatial_dims - 1]
        return jnp.zeros(leading_shape, dtype=x.real.dtype) + ldj

    def __call__(self, v, ldj=0.0, decode=False, return_ldj=False):
        if decode:
            if return_ldj:
                return self.decode_and_ldj(v, ldj)
            else:
                return self.decode(v)
        else:
            if return_ldj:
                return self.encode_and_ldj(v, ldj)
            else:
                return self.encode(v)

    def nll(self, z, ldj):
        num_batches = z.ndim - 1 - self.num_spatial_dims
        spatial_dim = self.dim
        event_dim = z.shape[-1] * spatial_dim

        z_flat = jnp.moveaxis(z, -1, num_batches)

        z_flat = z_flat.reshape(-1, spatial_dim)

        log_pz = multivariate_normal.logpdf(
            z_flat,
            self.mean.value,
            self.cov.value,
        )

        log_pz = log_pz.reshape(*z.shape[:num_batches], -1).sum(axis=-1)
        ldj = self._ldj_like(z, ldj)

        log_px = log_pz + ldj

        nll_per_slice = -log_px
        nll = nll_per_slice.mean()

        nll_per_dim = nll / event_dim
        return nll_per_dim


class GlowAutoencoder(nnx.Module):
    """Autoencoder Adapter backed by an invertible Glow flow."""

    def __init__(
        self,
        spatial_dims=1,
        channels=1,
        latent_dim=128,
        complex_valued=False,
        convert_complex_to_real=False,
        complex_latent=False,
        encoder_args=None,
        decoder_args=None,
        kernel_init=None,
        resolution=None,
        num_layers=4,
        *,
        rngs,
        **glow_args,
    ):
        del decoder_args
        if complex_valued and not convert_complex_to_real:
            raise ValueError(
                "GlowAutoencoder is real-valued. Set convert_complex_to_real=True for complex data."
            )
        flow_latent_dim = latent_dim * 2 if complex_latent else latent_dim
        if flow_latent_dim % 2 != 0:
            raise ValueError(
                "GlowAutoencoder requires an even latent_dim for affine coupling splits."
            )

        encoder_args = {} if encoder_args is None else dict(encoder_args)
        flow_layers = int(glow_args.pop("num_layers", num_layers))
        coupling_args = encoder_args | glow_args
        coupling_args.pop("num_layers", None)
        if kernel_init is not None:
            coupling_args.setdefault("kernel_init", kernel_init)
        coupling_args["spatial_dims"] = spatial_dims

        input_channels = channels * (2 if convert_complex_to_real else 1)
        output_channels = input_channels
        resolution = resolution or (64,) * spatial_dims

        self.flow = Glow(
            input_channels,
            flow_latent_dim,
            flow_layers,
            rngs=rngs,
            resolution=resolution,
            **coupling_args,
        )
        self.convert_complex_to_real = convert_complex_to_real
        self.complex_latent = complex_latent
        self.output_channels = output_channels
        self.spatial_dims = spatial_dims
        self.spatial_axes = tuple(range(-self.spatial_dims - 1, -1))

    def _real_to_complex_latent(self, latent):
        if not self.complex_latent:
            return latent
        real, imag = jnp.split(latent, 2, axis=-1)
        return real + 1j * imag

    def _complex_to_real_latent(self, latent):
        if not self.complex_latent:
            return latent
        if not jnp.issubdtype(latent.dtype, jnp.complexfloating):
            return latent
        return jnp.concatenate([latent.real, latent.imag], axis=-1)

    def encode(self, u):
        if self.convert_complex_to_real:
            u = complex_to_real(u)
        return self._real_to_complex_latent(self.flow.encode(u))

    def encode_and_ldj(self, u, ldj=0.0):
        if self.convert_complex_to_real:
            u = complex_to_real(u)
        z, ldj = self.flow.encode_and_ldj(u, ldj)
        return self._real_to_complex_latent(z), ldj

    def decode(self, latent, resolution=None):
        del resolution
        latent = self._complex_to_real_latent(latent)
        u = self.flow.decode(latent)
        if self.convert_complex_to_real:
            u = real_to_complex(u)
        return u

    def aggregate(self, latent):
        return latent.mean(self.spatial_axes)

    def __call__(self, u):
        return self.decode(self.encode(u))

    def nll(self, z, ldj):
        z = self._complex_to_real_latent(z)
        return self.flow.nll(z, ldj)
