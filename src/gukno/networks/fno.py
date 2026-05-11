from flax import nnx
from jax import random
import jax.numpy as jnp
import jax
from .mlp import MLP
import math

from gukno.utils.complex_batch_norm import ComplexBatchNorm

from gukno.utils.activation_fns import get_activation_fn
from gukno.utils.kernel_inits import get_kernel_init

default_kernel_init = get_kernel_init("orthogonal")
default_bias_init = nnx.initializers.zeros_init()

default_activation = get_activation_fn("gelu")
default_complex_activation = get_activation_fn("c_gelu")

identity_init = get_kernel_init("identity")

class SpectralConv(nnx.Module):
    def __init__(
            self,
            in_channels,
            out_channels,
            n_modes,
            *,
            rngs,
            kernel_init = default_kernel_init,
            shared_params = False,
            complex_input = False,
            ):
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.complex_input = complex_input

        self.n_modes = n_modes # tuple of (modes_x, modes_y, ...), number of modes to keep in each direction
        self.ndim = len(self.n_modes)

        self.spatial_axes = tuple(range(-self.ndim - 1, -1))
        if self.complex_input:
            self.shift_axes = self.spatial_axes
            self.fft = jnp.fft.fftn
            self.ifft = jnp.fft.ifftn
        else:
            self.shift_axes = self.spatial_axes[:-1]  # all but the last axis
            self.fft = jnp.fft.rfftn
            self.ifft = jnp.fft.irfftn

        if shared_params: # weight sharing, use same kernel for every mode
            self.fourier_kernel = nnx.Linear(in_channels, out_channels, rngs=rngs, kernel_init=kernel_init, use_bias=False, param_dtype=jnp.complex64)
        else:
            einsum_indices = ''.join(chr(ord('i') + d) for d in range(self.ndim))  # e.g. 'i' for 1D, 'ij' for 2D, 'ijk' for 3D
            einsum_str = f"...{einsum_indices}c,{einsum_indices}cz->...{einsum_indices}z" # (batch, *modes, in), (in, out,*modes) -> (batch, *modes, out)

            def spectral_kernel_init(key, shape, dtype):
                """Use same initialization for every mode"""
                total_modes = math.prod(shape[:-2])
                keys = random.split(key, total_modes)
                mats = jax.vmap(kernel_init, in_axes=(0, None, None), out_axes=0)(keys, (shape[-2], shape[-1]), dtype)
                return mats.reshape(shape)/jnp.sqrt(total_modes)

            self.fourier_kernel = nnx.Einsum(
                einsum_str,
                (*self.n_modes, in_channels, out_channels),
                rngs=rngs,
                kernel_init=spectral_kernel_init,
                param_dtype=jnp.complex64,
            )

    def __call__(self, v):
        n_batch_dims = v.ndim - self.ndim  - 1
        spatial_shape = v.shape[-self.ndim -1:-1]
        slices = (slice(None),) * n_batch_dims # slices for the batch dimensions

        # compute Fourier coeffs
        v_hat = self.fft(v, axes=self.spatial_axes)
        fourier_shape = v_hat.shape[-self.ndim -1:-1]

        if self.complex_input:
            # Standard centered slices for all axes
            slices += tuple(
                slice(center - kept_modes // 2, center + (kept_modes + 1) // 2)
                for max_modes, kept_modes in zip(fourier_shape, self.n_modes)
                for center in [max_modes // 2]
            )
        else:
            # Real FFT: center slices for all but the last axis, "from zero" on the last
            slices += (
                tuple(
                    slice(center - kept_modes // 2, center + (kept_modes + 1) // 2)
                    for max_modes, kept_modes in zip(fourier_shape[:-1], self.n_modes[:-1])
                    for center in [max_modes // 2]
                )
                + (slice(0, self.n_modes[-1]),)  # last axis: only positive frequencies
            )

        # slices for the channel dimension
        slices += (slice(None),)

        # apply shift so that the 0 frequency is in the center in all dimensions
        v_hat_shift = jnp.fft.fftshift(v_hat, axes=self.shift_axes)

        # truncate to the kept modes
        v_hat_trunc = v_hat_shift[slices]

        # apply the Fourier kernel
        out_hat = self.fourier_kernel(v_hat_trunc)
        out_hat_padded = jnp.zeros((v_hat.shape[:-1] + (self.out_channels,)), dtype = v_hat.dtype)
        out_hat_padded = out_hat_padded.at[slices].set(out_hat)

        # invert the shift
        out_hat_padded = jnp.fft.ifftshift(out_hat_padded, axes=self.shift_axes)

        # return to physical space
        out = self.ifft(out_hat_padded, s=spatial_shape, axes=self.spatial_axes)

        return out

    @property
    def n_modes(self):
        return self._n_modes

    @n_modes.setter
    def n_modes(self, n_modes):
        if isinstance(n_modes, int): # Should happen for 1D FNO only
            n_modes = (n_modes,)

        # for real fft, the last axis only half of the modes are needed
        if not self.complex_input:
            n_modes = n_modes[:-1] + (n_modes[-1] // 2 + 1,)
        self._n_modes = n_modes

class SoftGating(nnx.Module):
    def __init__(self, channels):
        self.weight = nnx.Param(jnp.ones(channels))
        self.bias = nnx.Param(jnp.zeros(channels))
    def __call__(self, v):
        return v * self.weight + self.bias

class FNOBlock(nnx.Module):
    """Single FNO Block"""
    def __init__(
        self,
        in_channels,
        out_channels,
        modes,
        *,
        rngs,
        kernel_init = default_kernel_init,
        bias_init = default_bias_init,
        param_dtype = jnp.float32,
        activation = default_activation,
        skip_type='linear',
        channel_mlp_dropout=0.0,
        channel_mlp_expansion=0.5,
        original_fno_backbone=False,
        shared_params=False,
        complex_input=False,
        complex_weights=False,
        norm = "group_norm",
        pre_activation = False,
        ):

        if complex_weights:
            param_dtype = jnp.complex64

        if complex_weights or complex_input:
            activation = get_activation_fn("c_gelu")

        self.spectral_conv = SpectralConv(
                in_channels,
                out_channels,
                modes,
                rngs=rngs,
                kernel_init=kernel_init,
                shared_params=shared_params,
                complex_input=complex_input,
        )

        self.activation = activation

        if skip_type == 'soft-gating':
            if complex_weights:
                raise NotImplementedError("SoftGating with complex weights not implemented yet.")
            assert in_channels == out_channels, "SoftGating requires in_channels to be equal to out_channels"
            if not original_fno_backbone:
                self.skip1 = SoftGating(in_channels)
            self.skip2 = SoftGating(in_channels)
        elif skip_type == 'linear':
            if not original_fno_backbone:
                self.skip1 = nnx.Linear(in_channels, out_channels, rngs = rngs, kernel_init=identity_init, bias_init=bias_init, param_dtype=param_dtype)
            self.skip2 = nnx.Linear(out_channels, out_channels, rngs = rngs, kernel_init=identity_init, bias_init=bias_init, param_dtype=param_dtype)
        elif skip_type == 'identity':
            assert in_channels == out_channels, "Identity skip requires in_channels to be equal to out_channels"
            if not original_fno_backbone:
                self.skip1 = nnx.identity
            self.skip2 = nnx.identity
        else:
            raise ValueError(f"Unknown skip_type: {skip_type}. Supported types are 'soft-gating', 'linear' and 'identity'.")

        if not original_fno_backbone:
            if norm == "instance_norm":
                self.norm1 = nnx.InstanceNorm(out_channels, rngs = rngs, param_dtype=param_dtype)
                self.norm2 = nnx.InstanceNorm(out_channels, rngs = rngs, param_dtype=param_dtype)
            elif norm == "group_norm":
                self.norm1 = nnx.GroupNorm(num_features=out_channels, num_groups=1, rngs=rngs, param_dtype=param_dtype, reduction_axes = tuple(range(-len(modes) - 1, 0))) # normalize over spatial dimensions and channels together
                self.norm2 = nnx.GroupNorm(num_features=out_channels, num_groups=1, rngs=rngs, param_dtype=param_dtype, reduction_axes = tuple(range(-len(modes) - 1, 0)))
            elif norm is None:
                self.norm1 = nnx.identity
                self.norm2 = nnx.identity
            else:
                raise ValueError(f"Unknown normalization: {norm}. Supported types are 'instance_norm', 'group_norm' and None.")

        if not original_fno_backbone:
            self.mlp = MLP(
                out_channels,
                out_channels,
                int(out_channels*channel_mlp_expansion),
                2,
                activation=activation,
                rngs=rngs,
                kernel_init=kernel_init,
                dropout=channel_mlp_dropout,
                complex_weights=complex_weights,
                complex_input=complex_input or complex_weights,
                complex_output=complex_input or complex_weights,
            )

        self.original_fno_backbone = original_fno_backbone
        self.pre_activation = pre_activation

    def __call__(self, v):
        # shape of v is (in_channels, spatial_shape)
        if self.original_fno_backbone:
            if self.pre_activation:
                v = self.spectral_conv(self.activation(v)) + self.skip2(v)
            else:
                v = self.activation(self.spectral_conv(v) + self.skip2(v))
        else:
            if self.pre_activation:
                v = self.norm1(self.activation(v))
                v = self.mlp(self.norm2(self.activation(self.spectral_conv(v) + self.skip1(v)))) + self.skip2(v)
            else:
                v_tmp = self.activation(self.norm1(self.spectral_conv(v)) + self.skip1(v))
                v = self.activation(self.norm2(self.mlp(v_tmp) + self.skip2(v)))
        return v

class FNOBlocks(nnx.Module):
    """Multiple FNO1d blocks with the same hidden dimension in succession"""
    def __init__(
        self,
        hidden_dim,
        modes,
        num_layers,
        *,
        rngs,
        kernel_init = default_kernel_init,
        bias_init = default_bias_init,
        activation = default_activation,
        skip_type = "linear",
        channel_mlp_dropout=0.0,
        channel_mlp_expansion=0.5,
        original_fno_backbone=False, # Whether to use the original FNO backbone (i.e. no MLPs, no layer normalization, no extra skip connection)
        shared_params=False,
        complex_input=False,
        complex_weights=False,
        norm = "group_norm",
        param_dtype = jnp.float32,
        pre_activation = False,
        ):

        @nnx.split_rngs(splits=num_layers)
        @nnx.vmap(in_axes=(0,), out_axes=0)
        def create_block(rngs: nnx.Rngs):
            return FNOBlock(
                hidden_dim,
                hidden_dim,
                modes,
                rngs=rngs,
                kernel_init=kernel_init,
                bias_init=bias_init,
                activation=activation,
                skip_type=skip_type,
                channel_mlp_dropout=channel_mlp_dropout,
                channel_mlp_expansion=channel_mlp_expansion,
                original_fno_backbone=original_fno_backbone,
                shared_params=shared_params,
                complex_input=complex_input,
                complex_weights=complex_weights,
                norm=norm,
                param_dtype=param_dtype,
                pre_activation=pre_activation,
                )
        self.blocks = create_block(rngs)
        self.num_layers = num_layers

    @nnx.scan(in_axes=(0,nnx.Carry), out_axes=nnx.Carry)
    def __call__(self, v):
        return self.blocks(v)


class FNO(nnx.Module):
    """Nonlinear operator that maps v(x,t) = (a(x),t) to u(x,t)

    Input: (a(x,t), x, t)
        Shapes:
            a(x,t): (n, )
            x: (n, )
            t: (1, )
    Outputs: u(x,t)
        Shapes:
            u(x,t): (n, )
    """
    def __init__(
        self,
        in_channels,
        out_channels,
        hidden_dim = None,
        modes = 16,
        num_layers = 4,
        spatial_dims = 1,
        *,
        rngs,
        kernel_init = default_kernel_init,
        bias_init = default_bias_init,
        activation = default_activation,
        dropout=0.0,
        lifting = "mlp", # user-defined lifting layer
        projection = "mlp", # user-defined projection layer
        lifting_channel_ratio=2,
        projection_channel_ratio=2,
        channel_mlp_expansion = 0.5,
        original_fno_backbone=False, # if true, use the original FNO backbone (i.e. no MLPs, no layer normalization, no extra skip connection)
        shared_params = False,
        complex_weights = False, # if true, use complex-valued weights throughout the entire network (like a CVNN)
        complex_input = False, # if true, treats input as complex-valued (for real data, the imaginary part is assumed to be zero)
        complex_output = False, # if false, discard the imaginary part of the output
        norm = "group_norm",
        param_dtype = jnp.float32,
        skip_type = "linear",
        pre_activation = False,
        ):

        if isinstance(modes, int):
            modes = (modes,) * spatial_dims

        hidden_dim = hidden_dim or max(in_channels, out_channels)

        if complex_weights:
            param_dtype = jnp.complex64

        if complex_weights or complex_input or complex_output:
            complex_input = True
            activation = get_activation_fn("c_gelu")

        self.complex_to_real = nnx.identity if complex_output else (lambda x: x.real)

        if num_layers == 1:
            self.hidden_layers = FNOBlock(
                hidden_dim,
                hidden_dim,
                modes,
                rngs=rngs,
                kernel_init=kernel_init,
                bias_init=bias_init,
                activation=activation,
                skip_type=skip_type,
                channel_mlp_dropout= dropout,
                channel_mlp_expansion= channel_mlp_expansion,
                original_fno_backbone=original_fno_backbone,
                shared_params=shared_params,
                complex_input=complex_input,
                complex_weights=complex_weights,
                norm=norm,
                param_dtype=param_dtype,
                pre_activation=pre_activation,
            )
        else:
            self.hidden_layers = FNOBlocks(
                hidden_dim,
                modes,
                num_layers,
                rngs=rngs,
                kernel_init=kernel_init,
                bias_init=bias_init,
                activation=activation,
                skip_type=skip_type,
                channel_mlp_dropout= dropout,
                channel_mlp_expansion= channel_mlp_expansion,
                original_fno_backbone=original_fno_backbone,
                shared_params=shared_params,
                complex_input=complex_input,
                complex_weights=complex_weights,
                norm=norm,
                param_dtype=param_dtype,
                pre_activation=pre_activation,
            )

        if lifting == "mlp":
            self.lifting = MLP(
                in_channels,
                hidden_dim,
                int(lifting_channel_ratio*hidden_dim),
                2,
                activation=activation,
                rngs=rngs,
                kernel_init=kernel_init,
                dropout=dropout,
                complex_weights=complex_weights,
                complex_input=complex_input,
                complex_output=complex_input,
            )
        elif lifting == "linear":
            self.lifting = nnx.Linear(
                in_channels,
                hidden_dim,
                rngs=rngs,
                kernel_init=kernel_init,
                bias_init=bias_init,
                param_dtype=param_dtype,
            )
        else:
            self.lifting = nnx.identity

        if projection == "mlp":
            self.projection  = MLP(
                hidden_dim,
                out_channels,
                int(projection_channel_ratio*hidden_dim),
                2,
                activation=activation,
                rngs=rngs,
                kernel_init=kernel_init,
                dropout=dropout,
                complex_weights=complex_weights,
                complex_output=complex_output,
                complex_input=complex_input,
            )
        elif projection == "linear":
            self.projection  = nnx.Linear(
                hidden_dim,
                out_channels,
                rngs=rngs,
                kernel_init=kernel_init,
                bias_init=bias_init,
                param_dtype=param_dtype,
            )
        else:
            self.projection  = nnx.identity

    def __call__(self,v):
        v = self.lifting(v)
        v = self.hidden_layers(v)
        v = self.projection(v)
        v = self.complex_to_real(v)
        return v