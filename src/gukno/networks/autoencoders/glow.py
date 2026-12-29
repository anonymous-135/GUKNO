from flax import nnx
import jax
import jax.numpy as jnp

from gukno.matrices.fixed_channel_mixing import (
    CHANNEL_MIXING_TYPES,
    FIXED_CHANNEL_MIXING_TYPES,
    FixedChannelMixing,
    LearnableSVDChannelMixing,
)
from gukno.matrices.lu import LUDecomposition
from gukno.matrices.stiefel import StiefelMatrix
from gukno.networks.backbones.fno import FNO
from gukno.matrices.injective import InjectiveMatrix
from .fourier_frame import CrossBandConditioner, FourierFrame, FourierGraphLift
from .reversible_spectral import LearnedFourierFrame, PointwiseConditioner
from .injective import ZeroPadTruncate
from math import prod
from gukno.utils.complex_real_conversion import complex_to_real, real_to_complex
from gukno.utils.soft_leaky_relu import soft_leaky_relu, soft_leaky_relu_inv


def _is_complex_dtype(dtype):
    return jnp.issubdtype(jnp.dtype(dtype), jnp.complexfloating)


def _real_dtype(dtype):
    dtype = jnp.dtype(dtype)
    if _is_complex_dtype(dtype):
        return jnp.empty((), dtype=dtype).real.dtype
    return dtype


def _ldj_factor(dtype):
    return 2 if _is_complex_dtype(dtype) else 1


@nnx.remat(graph=False, graph_updates=False)
def _coupling_network(network, x):
    """Evaluate a coupling network without retaining its inner activations.

    Glow blocks are reversible, so their inputs remain recoverable at every
    boundary.  The FNO inside a coupling is not itself reversible, however,
    and normally dominates the saved activations.  Rematerializing just this
    network keeps the exact forward map and recomputes those intermediates
    only when its VJP is evaluated.
    """
    return network(x)


def _call_coupling_network(network, x, *, rematerialize):
    if rematerialize:
        return _coupling_network(network, x)
    return network(x)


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
        log_scale = self.effective_log_scale
        scale = jnp.exp(log_scale)
        return x * scale + self.bias

    def encode_and_ldj(self, x, ldj):
        log_scale = self.effective_log_scale
        scale = jnp.exp(log_scale)

        x = x * scale + self.bias
        ldj += (
            _ldj_factor(self.param_dtype)
            * prod(x.shape[-self.spatial_dims - 1 : -1])
            * jnp.sum(log_scale.real)
        )
        return x, ldj

    def decode_and_ldj(self, y, ldj):
        log_scale = self.effective_log_scale
        y = (y - self.bias) * jnp.exp(-log_scale)
        ldj -= (
            _ldj_factor(self.param_dtype)
            * prod(y.shape[-self.spatial_dims - 1 : -1])
            * jnp.sum(log_scale.real)
        )
        return y, ldj

    def __call__(self, x):
        return self.encode(x)

    def decode(self, y):
        log_scale = self.effective_log_scale
        return (y - self.bias) * jnp.exp(-log_scale)

    @property
    def effective_log_scale(self):
        log_scale = self.log_scale.value
        if _is_complex_dtype(log_scale.dtype):
            return self.clamp(log_scale.real) + 1j * log_scale.imag
        return self.clamp(log_scale)

    def clamp(self, s, alpha=1.9):
        return 2 * alpha / jnp.pi * jnp.arctan(s / alpha)

    def clamp_inverse(self, y, alpha=1.9):
        return alpha * jnp.tan(y * jnp.pi / (2 * alpha))


class CouplingLayerAffine(nnx.Module):
    # Older saved models lack this attribute; they never rematerialized.
    rematerialize_network = False

    def __init__(self, d_out, hidden_dim=None, modes=16, *, rngs, **kwargs):

        assert d_out % 2 == 0, "Output dimension must be even"

        spatial_dims = kwargs.pop("spatial_dims", 1)
        self.scale_clamp = kwargs.pop("scale_clamp", 1.9)
        # This option applies only to additive couplings, but remains in the
        # shared Glow configuration so users can switch coupling type without
        # rebuilding the config schema.
        kwargs.pop("additive_shift_clamp", None)
        init_scale = float(kwargs.pop("coupling_init_scale", 0.0))
        self.rematerialize_network = bool(
            kwargs.pop("remat_coupling_network", False)
        )
        self.spatial_dims = spatial_dims
        self.complex_valued = kwargs.get("complex_input", False) or kwargs.get("complex_output", False)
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

        self._initialize(init_scale)
        self.initialized = True

    def _initialize(self, init_scale=0.0):
        # With the default scale of zero the coupling starts as the identity.
        # A positive scale shrinks the random kernel instead, so the block
        # starts nonlinear (the map stays exactly invertible either way).
        if init_scale < 0.0:
            raise ValueError("coupling_init_scale must be non-negative.")
        self.network.projection.bias.value = jnp.zeros_like(
            self.network.projection.bias.value
        )
        self.network.projection.kernel.value = (
            init_scale * self.network.projection.kernel.value
        )

    def encode(self, z):
        z1, z2 = self.split(z)

        network_output = _call_coupling_network(
            self.network,
            z1,
            rematerialize=self.rematerialize_network,
        )
        log_scale, shift = jnp.split(network_output, 2, axis=-1)
        log_scale = self.effective_log_scale(log_scale)
        scale = jnp.exp(log_scale)

        z2 = (z2 + shift) * scale

        z = self.merge(z1, z2)
        return z

    def decode(self, z):
        z1, z2 = self.split(z)
        network_output = _call_coupling_network(
            self.network,
            z1,
            rematerialize=self.rematerialize_network,
        )
        log_scale, shift = jnp.split(network_output, 2, axis=-1)
        log_scale = self.effective_log_scale(log_scale)
        scale_reciprocal = jnp.exp(-log_scale)

        z2 = z2 * scale_reciprocal - shift

        z = self.merge(z1, z2)
        return z

    def encode_and_ldj(self, z, ldj):
        z1, z2 = self.split(z)
        network_output = _call_coupling_network(
            self.network,
            z1,
            rematerialize=self.rematerialize_network,
        )
        log_scale, shift = jnp.split(network_output, 2, axis=-1)
        log_scale = self.effective_log_scale(log_scale)
        scale = jnp.exp(log_scale)

        z2 = (z2 + shift) * scale
        event_axes = tuple(
            range(log_scale.ndim - self.spatial_dims - 1, log_scale.ndim)
        )
        ldj += _ldj_factor(log_scale.dtype) * log_scale.real.sum(axis=event_axes)

        z = self.merge(z1, z2)
        return z, ldj

    def decode_and_ldj(self, z, ldj):
        z1, z2 = self.split(z)
        network_output = _call_coupling_network(
            self.network,
            z1,
            rematerialize=self.rematerialize_network,
        )
        log_scale, shift = jnp.split(network_output, 2, axis=-1)
        log_scale = self.effective_log_scale(log_scale)
        scale_reciprocal = jnp.exp(-log_scale)

        z2 = z2 * scale_reciprocal - shift
        event_axes = tuple(
            range(log_scale.ndim - self.spatial_dims - 1, log_scale.ndim)
        )
        ldj -= _ldj_factor(log_scale.dtype) * log_scale.real.sum(axis=event_axes)

        z = self.merge(z1, z2)
        return z, ldj

    def clamp(self, s):
        alpha = self.scale_clamp
        return 2 * alpha / jnp.pi * jnp.arctan(s / alpha)

    def effective_log_scale(self, log_scale):
        if jnp.issubdtype(log_scale.dtype, jnp.complexfloating):
            return self.clamp(log_scale.real) + 1j * log_scale.imag
        return self.clamp(log_scale)

    def split(self, z):
        return jnp.split(z, 2, axis=-1)

    def merge(self, z1, z2):
        return jnp.concatenate([z1, z2], axis=-1)


class CouplingLayerAdditive(nnx.Module):
    # Older saved models lack these attributes; they never rematerialized or
    # clamped the shift.
    rematerialize_network = False
    shift_clamp = 0.0

    def __init__(self, d_out, hidden_dim=None, modes=16, *, rngs, **kwargs):

        assert d_out % 2 == 0, "Output dimension must be even"

        spatial_dims = kwargs.pop("spatial_dims", 1)
        kwargs.pop("scale_clamp", None)
        self.shift_clamp = float(kwargs.pop("additive_shift_clamp", 0.0))
        init_scale = float(kwargs.pop("coupling_init_scale", 0.0))
        self.rematerialize_network = bool(
            kwargs.pop("remat_coupling_network", False)
        )
        if self.shift_clamp < 0.0:
            raise ValueError("additive_shift_clamp must be non-negative.")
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

        self._initialize(init_scale)
        self.initialized = True

    def _initialize(self, init_scale=0.0):
        # With the default scale of zero the coupling starts as the identity.
        # A positive scale shrinks the random kernel instead, so the block
        # starts nonlinear (the map stays exactly invertible either way).
        if init_scale < 0.0:
            raise ValueError("coupling_init_scale must be non-negative.")
        self.network.projection.bias.value = jnp.zeros_like(
            self.network.projection.bias.value
        )
        self.network.projection.kernel.value = (
            init_scale * self.network.projection.kernel.value
        )

    def encode(self, z):
        z1, z2 = self.split(z)
        shift = self._shift(z1)
        return self.merge(z1, z2 + shift)

    def decode(self, z):
        z1, z2 = self.split(z)
        shift = self._shift(z1)
        return self.merge(z1, z2 - shift)

    def _shift(self, z1):
        shift = _call_coupling_network(
            self.network,
            z1,
            rematerialize=self.rematerialize_network,
        )
        if self.shift_clamp == 0.0:
            return shift

        # Bound the magnitude without changing the phase of complex shifts.
        # The same deterministic map is used in both directions, so the
        # additive coupling remains exactly invertible.  Form the ratio before
        # applying a normal-sized epsilon: GPUs flush float32 subnormals to
        # zero, so using ``tiny / clamp`` can recreate the removable 0/0
        # singularity at the coupling's exact-zero initialization.
        magnitude = jnp.abs(shift)
        epsilon = jnp.finfo(magnitude.dtype).eps
        normalized = jnp.maximum(
            magnitude / self.shift_clamp,
            epsilon,
        )
        return shift * (jnp.tanh(normalized) / normalized)

    def encode_and_ldj(self, z, ldj):
        return self.encode(z), ldj

    def decode_and_ldj(self, z, ldj):
        return self.decode(z), ldj

    def split(self, z):
        return jnp.split(z, 2, axis=-1)

    def merge(self, z1, z2):
        return jnp.concatenate([z1, z2], axis=-1)


class StiefelChannelMixing(nnx.Module):
    """Learned norm-preserving channel mixing with zero log-determinant."""

    def __init__(
        self,
        dim,
        *,
        rngs,
        param_dtype=jnp.float32,
        method="cayley",
        dense_parameterization=True,
        trainable=True,
    ):
        self.stiefel_matrix = StiefelMatrix(
            dim,
            dim,
            method=method,
            rngs=rngs,
            param_dtype=param_dtype,
            dense_parameterization=dense_parameterization,
            trainable=trainable,
        )

    @property
    def matrix(self):
        return self.stiefel_matrix.matrix

    def encode(self, x):
        return self.stiefel_matrix.encode(x)

    def decode(self, y):
        return self.stiefel_matrix.decode(y)

    def encode_and_ldj(self, x, ldj, spatial_dims=None):
        del spatial_dims
        return self.encode(x), ldj

    def decode_and_ldj(self, y, ldj, spatial_dims=None):
        del spatial_dims
        return self.decode(y), ldj


class GlowBlock(nnx.Module):
    def __init__(
        self,
        dim,
        *,
        rngs,
        spatial_dims=1,
        coupling_type="affine",
        param_dtype=jnp.float32,
        channel_mixing="unitary_learnable",
        stiefel_method="cayley",
        stiefel_dense_parameterization=True,
        fixed_mixing_min_singular_value=0.5,
        fixed_mixing_max_singular_value=2.0,
        lu_clamp_log_scale=True,
        lu_log_scale_clamp=1.9,
        **kwargs,
    ):
        self.spatial_dims = spatial_dims
        self.act_norm = ActNorm(dim, spatial_dims=spatial_dims, param_dtype=param_dtype)
        if channel_mixing in {"lu", "lu_learnable"}:
            self.channel_mixing = LUDecomposition(
                dim,
                rngs=rngs,
                param_dtype=param_dtype,
                trainable=channel_mixing == "lu_learnable",
                clamp_log_scale=lu_clamp_log_scale,
                log_scale_clamp=lu_log_scale_clamp,
            )
        elif channel_mixing == "unitary_learnable":
            self.channel_mixing = StiefelChannelMixing(
                dim,
                rngs=rngs,
                param_dtype=param_dtype,
                method=stiefel_method,
                dense_parameterization=stiefel_dense_parameterization,
                trainable=True,
            )
        elif channel_mixing == "svd_volume_preserving_learnable":
            self.channel_mixing = LearnableSVDChannelMixing(
                dim,
                rngs=rngs,
                param_dtype=param_dtype,
                min_singular_value=fixed_mixing_min_singular_value,
                max_singular_value=fixed_mixing_max_singular_value,
                volume_preserving=True,
                method=stiefel_method,
                dense_parameterization=stiefel_dense_parameterization,
            )
        elif channel_mixing in FIXED_CHANNEL_MIXING_TYPES:
            self.channel_mixing = FixedChannelMixing(
                dim,
                matrix_type=channel_mixing,
                rngs=rngs,
                param_dtype=param_dtype,
                min_singular_value=fixed_mixing_min_singular_value,
                max_singular_value=fixed_mixing_max_singular_value,
            )
        else:
            raise ValueError(
                f"Unsupported channel_mixing '{channel_mixing}'. Expected one "
                f"of: {sorted(CHANNEL_MIXING_TYPES)}."
            )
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
        x = self.channel_mixing.encode(x)
        x = self.coupling.encode(x)
        return x

    def encode_and_ldj(self, x, ldj):
        x, ldj = self.act_norm.encode_and_ldj(x, ldj)
        x, ldj = self.channel_mixing.encode_and_ldj(
            x,
            ldj,
            spatial_dims=self.spatial_dims,
        )
        x, ldj = self.coupling.encode_and_ldj(x, ldj)
        return x, ldj

    def decode(self, y):
        y = self.coupling.decode(y)
        y = self.channel_mixing.decode(y)
        y = self.act_norm.decode(y)
        return y

    def decode_and_ldj(self, y, ldj):
        y, ldj = self.coupling.decode_and_ldj(y, ldj)
        y, ldj = self.channel_mixing.decode_and_ldj(
            y,
            ldj,
            spatial_dims=self.spatial_dims,
        )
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
        if jnp.issubdtype(x.dtype, jnp.complexfloating):
            return soft_leaky_relu(x.real, alpha=self.alpha) + 1j * soft_leaky_relu(
                x.imag, alpha=self.alpha
            )
        return soft_leaky_relu(x, alpha=self.alpha)

    def encode_and_ldj(self, x, ldj):
        y = self.encode(x)
        if jnp.issubdtype(x.dtype, jnp.complexfloating):
            ldj += (
                jnp.log(self._derivative(x.real)).sum(axis=self._event_axes(x))
                + jnp.log(self._derivative(x.imag)).sum(axis=self._event_axes(x))
            )
        else:
            ldj += jnp.log(self._derivative(x)).sum(axis=self._event_axes(x))
        return y, ldj

    def decode(self, y):
        if jnp.issubdtype(y.dtype, jnp.complexfloating):
            return soft_leaky_relu_inv(
                y.real, alpha=self.alpha
            ) + 1j * soft_leaky_relu_inv(y.imag, alpha=self.alpha)
        return soft_leaky_relu_inv(y, alpha=self.alpha)

    def decode_and_ldj(self, y, ldj):
        x = self.decode(y)
        if jnp.issubdtype(x.dtype, jnp.complexfloating):
            ldj -= (
                jnp.log(self._derivative(x.real)).sum(axis=self._event_axes(x))
                + jnp.log(self._derivative(x.imag)).sum(axis=self._event_axes(x))
            )
        else:
            ldj -= jnp.log(self._derivative(x)).sum(axis=self._event_axes(x))
        return x, ldj


class TwoLayerInjectiveLift(nnx.Module):
    """Two exact injective maps separated by a bijective activation."""

    def __init__(
        self,
        d_in,
        d_hidden,
        d_out,
        *,
        rngs,
        param_dtype=jnp.float32,
        trainable=False,
        alpha=0.3,
        stiefel_method="cayley",
        stiefel_dense_parameterization=True,
    ):
        if not d_in <= d_hidden <= d_out:
            raise ValueError(
                "Two-layer injective dimensions must satisfy "
                "d_in <= d_hidden <= d_out."
            )
        matrix_args = {
            "rngs": rngs,
            "param_dtype": param_dtype,
            "trainable": trainable,
            "method": stiefel_method,
            "dense_parameterization": stiefel_dense_parameterization,
        }
        self.first = InjectiveMatrix(d_in, d_hidden, **matrix_args)
        self.second = InjectiveMatrix(d_hidden, d_out, **matrix_args)
        self.activation = SoftLeakyReluTransform(alpha=alpha, spatial_dims=0)

    def encode(self, x):
        return self.second.encode(self.activation.encode(self.first.encode(x)))

    def decode(self, y):
        return self.first.decode(self.activation.decode(self.second.decode(y)))


class UnconstrainedInjectiveLift(nnx.Module):
    """Free linear lift/projector pair initialized as a left inverse.

    Unlike :class:`InjectiveMatrix`, neither matrix is constrained after
    initialization.  A data-space lifting reconstruction loss can therefore
    train the projector without imposing a Stiefel or Cholesky geometry.
    """

    def __init__(self, d_in, d_out, *, param_dtype=jnp.float32, rngs=None):
        del rngs
        if d_in > d_out:
            raise ValueError("An injective lift requires d_in <= d_out.")
        encoder = jnp.zeros((d_in, d_out), dtype=param_dtype)
        encoder = encoder.at[:, :d_in].set(jnp.eye(d_in, dtype=param_dtype))
        projector = encoder.conj().T
        self.encoder_matrix = nnx.Param(encoder)
        self.projector_matrix = nnx.Param(projector)

    def encode(self, x):
        return x @ self.encoder_matrix.value

    def decode(self, y):
        return y @ self.projector_matrix.value

    def left_inverse_loss(self):
        product = self.encoder_matrix.value @ self.projector_matrix.value
        identity = jnp.eye(product.shape[0], dtype=product.dtype)
        residual = product - identity
        return jnp.mean((residual.conj() * residual).real)

    def conditioning_statistics(self):
        singular_values = jnp.linalg.svd(
            self.encoder_matrix.value,
            compute_uv=False,
        )
        epsilon = jnp.finfo(singular_values.real.dtype).eps
        minimum = jnp.min(singular_values.real)
        maximum = jnp.max(singular_values.real)
        return minimum, maximum / jnp.maximum(minimum, epsilon)


class UnconstrainedMLPLift(nnx.Module):
    """Independent channel-wise MLPs for lifting and projecting.

    This is deliberately not an invertible network: the encoder and decoder
    have independent parameters and are tied only by the optional lifting-only
    reconstruction objective.  Every operation is pointwise in space.
    """

    def __init__(
        self,
        d_in,
        d_hidden,
        d_out,
        *,
        rngs,
        param_dtype=jnp.float32,
        alpha=0.3,
    ):
        if d_hidden <= 0:
            raise ValueError("The free MLP lift hidden dimension must be positive.")
        if d_in > d_out:
            raise ValueError("A lifting map requires d_in <= d_out.")
        linear_args = {
            "rngs": rngs,
            "param_dtype": param_dtype,
        }
        self.encoder_input = nnx.Linear(d_in, d_hidden, **linear_args)
        self.encoder_output = nnx.Linear(d_hidden, d_out, **linear_args)
        self.decoder_input = nnx.Linear(d_out, d_hidden, **linear_args)
        self.decoder_output = nnx.Linear(d_hidden, d_in, **linear_args)
        self.activation = SoftLeakyReluTransform(alpha=alpha, spatial_dims=0)

    def encode(self, x):
        return self.encoder_output(
            self.activation.encode(self.encoder_input(x))
        )

    def decode(self, y):
        return self.decoder_output(
            self.activation.encode(self.decoder_input(y))
        )


class FeatureInitLift(nnx.Module):
    """Lift ``u`` to ``[u, phi(u)]`` with learnable features started at useful ones.

    The first ``d_in`` output channels are ``u`` itself and the decoder reads
    them back, so the decoder is an exact left inverse for any feature values.
    The remaining channels are ``A h + h^* B h`` where ``h`` holds a few
    learnable Fourier-multiplier filters of ``u``. At initialization the
    filters are ``1, d/dx, d^2/dx^2, d^3/dx^3`` (nonlocal), and the channels
    hold the first derivatives and the products ``|u|^2``, ``|u_x|^2``, ... The
    other channels start as small random combinations. Everything is trainable.
    """

    def __init__(
        self,
        d_in,
        d_out,
        *,
        resolution,
        rngs,
        param_dtype=jnp.float32,
        modes=8,
        noise=0.01,
        input_scale=1.0,
    ):
        if d_in > d_out:
            raise ValueError("An injective lift requires d_in <= d_out.")
        self.d_in = d_in
        self.d_out = d_out
        self.sd = len(resolution)
        if self.sd not in (1, 2):
            raise ValueError("feature_init lift supports 1D and 2D fields.")
        self.input_scale = float(input_scale)
        self.modes = tuple(max(1, min(int(modes), n // 2)) for n in resolution)
        orders = (
            [(0,), (1,), (2,), (3,)]
            if self.sd == 1
            else [(0, 0), (1, 0), (0, 1), (2, 0)]
        )
        self.num_filters = len(orders)
        real = _real_dtype(param_dtype)
        grids = jnp.meshgrid(
            *[jnp.arange(-m, m, dtype=real) / m for m in self.modes], indexing="ij"
        )
        multiplier = jnp.ones(grids[0].shape, dtype=jnp.result_type(real, jnp.complex64))
        filters = []
        for order in orders:
            w = multiplier
            for grid, power in zip(grids, order, strict=True):
                w = w * (1j * grid) ** power
            filters.append(w)
        filters = jnp.stack(filters, axis=-1)  # (*modes, C)
        self.filter_real = nnx.Param(filters.real.astype(real))
        self.filter_imag = nnx.Param(filters.imag.astype(real))

        num_extra = d_out - d_in
        dim = d_in * self.num_filters
        # Channel layout of h: (input channel, filter); filter 0 is u itself.
        def index(channel, flt):
            return channel * self.num_filters + flt

        key_a, key_b, key_ai, key_bi = (rngs.params() for _ in range(4))
        scale_a = noise / jnp.sqrt(dim)
        scale_b = noise / dim
        a = scale_a * jax.random.normal(key_a, (num_extra, dim), real)
        b = scale_b * jax.random.normal(key_b, (num_extra, dim, dim), real)
        if _is_complex_dtype(param_dtype):
            a = a + 1j * scale_a * jax.random.normal(key_ai, (num_extra, dim), real)
            b = b + 1j * scale_b * jax.random.normal(key_bi, (num_extra, dim, dim), real)
        a = a.astype(param_dtype)
        b = b.astype(param_dtype)
        row = 0
        for channel in range(d_in):
            structured = []  # (kind, indices)
            for flt in range(1, self.num_filters):
                structured.append(("a", index(channel, flt), None))
            for flt in range(self.num_filters):
                structured.append(("b", index(channel, flt), index(channel, flt)))
            structured.append(("b", index(channel, 0), index(channel, 1)))
            for kind, i, j in structured:
                if row >= num_extra:
                    break
                # Structured rows replace the random ones.
                if kind == "a":
                    a = a.at[row].set(0).at[row, i].set(1)
                    b = b.at[row].set(0)
                else:
                    a = a.at[row].set(0)
                    b = b.at[row].set(0).at[row, i, j].set(1)
                row += 1
        self.linear = nnx.Param(a)
        self.quadratic = nnx.Param(b)
        self.log_gain = nnx.Param(jnp.zeros((num_extra,), dtype=real))

    def _filtered(self, x):
        """Return ``h`` of shape ``(..., *space, d_in * num_filters)``."""
        sd = self.sd
        x = x / self.input_scale
        fft_axes = tuple(range(-sd - 1, -1))
        spectrum = jnp.fft.fftn(x, axes=fft_axes)
        sizes = x.shape[-sd - 1 : -1]
        index = [jnp.arange(-m, m) % n for m, n in zip(self.modes, sizes, strict=True)]
        low = spectrum[(Ellipsis, *jnp.ix_(*index), slice(None))]
        w = self.filter_real.value + 1j * self.filter_imag.value  # (*modes2, C)
        low = low[..., None] * w[..., None, :]  # (..., *m2, d_in, C)
        full = jnp.zeros(x.shape + (self.num_filters,), dtype=low.dtype)
        full = full.at[(Ellipsis, *jnp.ix_(*index), slice(None), slice(None))].set(low)
        h = jnp.fft.ifftn(full, axes=tuple(range(-sd - 2, -2)))
        if not jnp.issubdtype(x.dtype, jnp.complexfloating):
            h = h.real
        return h.reshape(h.shape[:-2] + (self.d_in * self.num_filters,))

    def encode(self, x):
        h = self._filtered(x)
        h = h.astype(jnp.result_type(h.dtype, self.linear.value.dtype))
        features = jnp.einsum("...d,kd->...k", h, self.linear.value)
        features = features + jnp.einsum(
            "...c,...d,kcd->...k", jnp.conj(h), h, self.quadratic.value
        )
        features = features * jnp.exp(self.log_gain.value)
        return jnp.concatenate([x, features.astype(x.dtype)], axis=-1)

    def decode(self, y):
        return y[..., : self.d_in]

    def calibrate_gains(self, states):
        """Scale each feature channel to the RMS of ``u`` (one-time, from data).

        The gains stay trainable. Without this the derivative and quadratic
        features start far from the amplitude of ``u`` and the pointwise Gram
        is dominated by the ``u`` channel.
        """
        self.log_gain.value = jnp.zeros_like(self.log_gain.value)
        z = self.encode(states)
        target = jnp.sqrt(jnp.mean(jnp.abs(z[..., : self.d_in]) ** 2))
        rms = jnp.sqrt(jnp.mean(jnp.abs(z[..., self.d_in :]) ** 2, axis=tuple(range(z.ndim - 1))))
        gain = jnp.log(target / jnp.maximum(rms, 1e-8))
        self.log_gain.value = jnp.clip(gain, -8.0, 8.0).astype(self.log_gain.value.dtype)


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
        channel_lift="zero_pad",
        channel_mixing="unitary_learnable",
        stiefel_method="cayley",
        stiefel_dense_parameterization=True,
        param_dtype=jnp.float32,
        injective_trainable=False,
        injective_hidden_dim=None,
        injective_activation_alpha=0.3,
        free_mlp_hidden_dim=None,
        free_mlp_activation_alpha=0.3,
        fourier_bands=8,
        cross_band_width=16,
        cross_band_input_rms=0.05,
        feature_lift_modes=8,
        feature_lift_noise=0.01,
        feature_lift_input_scale=1.0,
        lu_clamp_log_scale=True,
        lu_log_scale_clamp=1.9,
        **kwargs,
    ):

        midpoint_dim = (d_in + d_out) // 2
        injective_hidden_dim = (
            midpoint_dim
            if injective_hidden_dim is None or int(injective_hidden_dim) <= 0
            else int(injective_hidden_dim)
        )
        free_mlp_hidden_dim = (
            midpoint_dim
            if free_mlp_hidden_dim is None or int(free_mlp_hidden_dim) <= 0
            else int(free_mlp_hidden_dim)
        )

        if channel_lift == "injective":
            self.lift_project = InjectiveMatrix(
                d_in,
                d_out,
                rngs=rngs,
                param_dtype=param_dtype,
                trainable=injective_trainable,
                method=stiefel_method,
                dense_parameterization=stiefel_dense_parameterization,
            )
        elif channel_lift == "injective_two_layer":
            self.lift_project = TwoLayerInjectiveLift(
                d_in,
                injective_hidden_dim,
                d_out,
                rngs=rngs,
                param_dtype=param_dtype,
                trainable=injective_trainable,
                alpha=injective_activation_alpha,
                stiefel_method=stiefel_method,
                stiefel_dense_parameterization=stiefel_dense_parameterization,
            )
        elif channel_lift in {"free_linear", "unconstrained"}:
            self.lift_project = UnconstrainedInjectiveLift(
                d_in,
                d_out,
                rngs=rngs,
                param_dtype=param_dtype,
            )
        elif channel_lift == "free_mlp":
            self.lift_project = UnconstrainedMLPLift(
                d_in,
                free_mlp_hidden_dim,
                d_out,
                rngs=rngs,
                param_dtype=param_dtype,
                alpha=free_mlp_activation_alpha,
            )
        elif channel_lift in {"fourier_frame", "learned_fourier_frame", "fourier_graph"}:
            if len(resolution) != 1:
                raise ValueError("Fourier observable experiments require a 1D periodic field.")
            if channel_lift == "learned_fourier_frame":
                frame = LearnedFourierFrame(d_in, d_out, bands=fourier_bands, param_dtype=param_dtype)
            else:
                frame = FourierFrame(d_in, d_out, bands=fourier_bands, signed=_is_complex_dtype(param_dtype))
            if channel_lift != "fourier_graph":
                self.lift_project = frame
            else:
                if num_layers != 0:
                    raise ValueError("fourier_graph uses no Glow blocks; set num_layers=0.")
                network_args = {k: kwargs[k] for k in (
                    "kernel_init", "complex_input", "complex_output", "complex_weights",
                    "spectral_conv_type", "original_fno_backbone", "norm", "pre_activation",
                    "shared_params",
                ) if k in kwargs}
                self.lift_project = FourierGraphLift(
                    frame, hidden_dim=kwargs.get("hidden_dim", d_out), modes=kwargs.get("modes", 16),
                    param_dtype=param_dtype, rngs=rngs, **network_args,
                )
        elif channel_lift == "feature_init":
            self.lift_project = FeatureInitLift(
                d_in,
                d_out,
                resolution=tuple(resolution),
                rngs=rngs,
                param_dtype=param_dtype,
                modes=feature_lift_modes,
                noise=feature_lift_noise,
                input_scale=feature_lift_input_scale,
            )
        elif channel_lift in {"pad", "zero_pad"}:
            self.lift_project = ZeroPadTruncate(d_in, d_out, rngs=rngs)
        else:
            raise ValueError(
                "channel_lift must be 'injective', 'injective_two_layer', "
                "'free_linear', 'free_mlp', 'unconstrained', 'feature_init', "
                "'fourier_frame', 'learned_fourier_frame', 'fourier_graph', 'pad', or 'zero_pad'."
            )
        self.num_spatial_dims = len(resolution)
        self.real_dtype = _real_dtype(param_dtype)
        coupling_spatial_dims = kwargs.pop("spatial_dims", self.num_spatial_dims)
        if coupling_spatial_dims != self.num_spatial_dims:
            raise ValueError("Glow spatial_dims must match the length of resolution.")

        wrappers = {"cross_band_additive": CrossBandConditioner,
                    "pointwise_additive": PointwiseConditioner}
        def make_block():
            return GlowBlock(
                d_out, rngs=rngs, spatial_dims=coupling_spatial_dims,
                coupling_type="additive" if coupling_type in wrappers else coupling_type,
                param_dtype=param_dtype, channel_mixing=channel_mixing,
                stiefel_method=stiefel_method, stiefel_dense_parameterization=stiefel_dense_parameterization,
                lu_clamp_log_scale=lu_clamp_log_scale, lu_log_scale_clamp=lu_log_scale_clamp, **kwargs,
            )

        self.blocks = nnx.List([make_block() for _ in range(num_layers)])
        # Wrap after creating *all* base networks to keep seeded controls paired.
        if coupling_type in wrappers:
            for block in self.blocks:
                block.coupling.network = wrappers[coupling_type](
                    block.coupling.network, d_out // 2, bands=fourier_bands,
                    width=cross_band_width, input_rms=cross_band_input_rms,
                    param_dtype=param_dtype, rngs=rngs, spatial_dims=coupling_spatial_dims,
                )
        if inter_block_activation == "soft_leaky_relu":
            activations = [SoftLeakyReluTransform(alpha=inter_block_activation_alpha, spatial_dims=coupling_spatial_dims)
                           for _ in range(num_layers - 1)]
        elif inter_block_activation in {None, "none"}:
            activations = []
        else:
            raise ValueError(f"Unknown inter-block activation: {inter_block_activation}")
        self.activations = nnx.List(activations)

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
        if jnp.issubdtype(z.dtype, jnp.complexfloating):
            z = jnp.concatenate([z.real, z.imag], axis=-1)
        num_batches = z.ndim - 1 - self.num_spatial_dims
        event_axes = tuple(range(num_batches, z.ndim))
        event_dim = prod(z.shape[num_batches:])
        log_two_pi = jnp.log(jnp.asarray(2.0 * jnp.pi, dtype=z.dtype))
        log_pz = -0.5 * jnp.sum(z**2 + log_two_pi, axis=event_axes)
        ldj = self._ldj_like(z, ldj)
        return -(log_pz + ldj).mean() / event_dim

    def lift_inverse_loss(self):
        if not hasattr(self.lift_project, "left_inverse_loss"):
            return jnp.asarray(0.0, dtype=self.real_dtype)
        return self.lift_project.left_inverse_loss()

    def reconstruct_lift(self, v):
        """Apply only the channel lift and its projector, skipping Glow."""
        return self.lift_project.decode(self.lift_project.encode(v))

    def lift_reconstruction_loss(self, v):
        """Return physical-channel MSE for the lifting boundary alone."""
        residual = self.reconstruct_lift(v) - v
        return jnp.mean(jnp.abs(residual) ** 2)

    def lift_conditioning_statistics(self):
        if not hasattr(self.lift_project, "conditioning_statistics"):
            one = jnp.asarray(1.0, dtype=self.real_dtype)
            return one, one
        return self.lift_project.conditioning_statistics()


class _GlowEncoder(nnx.Module):
    def __init__(self, *, flow, convert_complex_to_real):
        self.flow = flow
        self.convert_complex_to_real = convert_complex_to_real

    def __call__(self, u):
        if self.convert_complex_to_real:
            u = complex_to_real(u)
        return self.flow.encode(u)

    def encode(self, u):
        return self(u)

    def encode_and_ldj(self, u, ldj=0.0):
        if self.convert_complex_to_real:
            u = complex_to_real(u)
        return self.flow.encode_and_ldj(u, ldj)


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
        channel_lift="zero_pad",
        channel_mixing="unitary_learnable",
        stiefel_method="cayley",
        stiefel_dense_parameterization=True,
        *,
        rngs,
        **glow_args,
    ):
        if convert_complex_to_real and not complex_valued:
            raise ValueError(
                "convert_complex_to_real=True requires a complex-valued physical field."
            )
        if convert_complex_to_real and complex_latent:
            raise ValueError(
                "Complex physical fields converted to real channels require a real latent space."
            )
        if complex_valued and not convert_complex_to_real and not complex_latent:
            raise ValueError(
                "Native complex physical fields require a complex latent space."
            )

        self.complex_valued = complex_valued
        self.convert_complex_to_real = convert_complex_to_real
        self.complex_latent = complex_latent
        complex_flow = complex_latent
        param_dtype = jnp.complex64 if complex_flow else jnp.float32
        flow_latent_dim = latent_dim
        if flow_latent_dim % 2 != 0:
            raise ValueError(
                "GlowAutoencoder requires an even latent_dim for affine coupling splits."
            )

        encoder_args = {} if encoder_args is None else dict(encoder_args)
        del decoder_args  # the decoder is the encoder's inverse
        flow_layers = int(glow_args.pop("num_layers", num_layers))

        coupling_args = encoder_args | glow_args
        coupling_args.pop("num_layers", None)
        if kernel_init is not None:
            coupling_args.setdefault("kernel_init", kernel_init)
        coupling_args["spatial_dims"] = spatial_dims
        if complex_flow:
            coupling_args["complex_input"] = True
            coupling_args["complex_output"] = True
            coupling_args["complex_weights"] = True

        input_channels = channels * (2 if convert_complex_to_real else 1)
        output_channels = input_channels
        resolution = resolution or (64,) * spatial_dims

        self.flow = Glow(
            input_channels,
            flow_latent_dim,
            flow_layers,
            rngs=rngs,
            resolution=resolution,
            channel_lift=channel_lift,
            channel_mixing=channel_mixing,
            stiefel_method=stiefel_method,
            stiefel_dense_parameterization=stiefel_dense_parameterization,
            param_dtype=param_dtype,
            **coupling_args,
        )
        self.output_channels = output_channels
        self.spatial_dims = spatial_dims
        self.spatial_axes = tuple(range(-self.spatial_dims - 1, -1))

    @property
    def encoder(self):
        return _GlowEncoder(
            flow=self.flow,
            convert_complex_to_real=self.convert_complex_to_real,
        )

    def _real_to_complex_latent(self, latent):
        return latent

    def _complex_to_real_latent(self, latent):
        return latent

    def encode(self, u):
        if self.convert_complex_to_real:
            u = complex_to_real(u)
        return self.flow.encode(u)

    def encode_and_ldj(self, u, ldj=0.0):
        if self.convert_complex_to_real:
            u = complex_to_real(u)
        return self.flow.encode_and_ldj(u, ldj)

    def decode(self, latent, resolution=None):
        del resolution
        u = self.flow.decode(latent)
        if self.convert_complex_to_real:
            u = real_to_complex(u)
        elif not self.complex_valued:
            u = u.real
        return u

    def aggregate(self, latent):
        return latent.mean(self.spatial_axes)

    def __call__(self, u):
        return self.decode(self.encode(u))

    def nll(self, z, ldj):
        return self.flow.nll(z, ldj)

    def lift_inverse_loss(self):
        return self.flow.lift_inverse_loss()

    def lift_reconstruction_loss(self, u):
        """Score only lift/project round trips, excluding all Glow blocks."""
        if self.convert_complex_to_real:
            u = complex_to_real(u)
        lifted = self.flow.lift_project.encode(u)
        reconstruction = self.flow.lift_project.decode(lifted)
        return jnp.mean(jnp.abs(reconstruction - u) ** 2)

    def lift_conditioning_statistics(self):
        return self.flow.lift_conditioning_statistics()
