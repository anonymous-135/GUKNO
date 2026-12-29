"""A modern U-Net stepper baseline (1D and 2D, periodic).

The architecture follows the "modern U-Net" of PDEArena (Gupta & Brandstetter,
2022), also used in The Well and APEBench: pre-activation residual blocks
(GroupNorm -> GELU -> conv, twice, plus a residual), channel multipliers per
level, strided-conv downsampling, upsampling with skip concatenation, and a
middle block at the coarsest level. Every convolution pads circularly, so the
network is translation-equivariant on the periodic domain (like the PDEs).

The rollout, gradient truncation and inference are those of ``FNOStepper``:
only the one-step map differs, so the two steppers train under the same loss
and protocol.
"""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
from flax import nnx

from baselines.fno_stepper import FNOStepper
from gukno.utils.complex_real_conversion import complex_to_real, real_to_complex


class PeriodicConv(nnx.Module):
    """A convolution over the spatial axes with circular padding.

    Input and output are channels-last: (batch, spatial..., channels).
    """

    def __init__(self, in_features, out_features, spatial_dims, kernel_size=3,
                 stride=1, *, kernel_init=None, rngs):
        self.pad = (kernel_size - 1) // 2
        self.spatial_dims = spatial_dims
        kwargs = {} if kernel_init is None else {"kernel_init": kernel_init}
        self.conv = nnx.Conv(
            in_features,
            out_features,
            kernel_size=(kernel_size,) * spatial_dims,
            strides=(stride,) * spatial_dims,
            padding="VALID",
            rngs=rngs,
            **kwargs,
        )

    def __call__(self, x):
        if self.pad:
            widths = [(0, 0)] + [(self.pad, self.pad)] * self.spatial_dims + [(0, 0)]
            x = jnp.pad(x, widths, mode="wrap")
        return self.conv(x)


def _group_norm(channels, groups, rngs):
    return nnx.GroupNorm(channels, num_groups=min(groups, channels), rngs=rngs)


class ResidualBlock(nnx.Module):
    """Pre-activation residual block: (norm, GELU, conv) x 2 plus a skip."""

    def __init__(self, in_features, out_features, spatial_dims, groups, *, rngs):
        self.norm1 = _group_norm(in_features, groups, rngs)
        self.conv1 = PeriodicConv(in_features, out_features, spatial_dims, rngs=rngs)
        self.norm2 = _group_norm(out_features, groups, rngs)
        # Zero-initialized last conv: every block starts as the identity map.
        self.conv2 = PeriodicConv(out_features, out_features, spatial_dims,
                                  kernel_init=nnx.initializers.zeros, rngs=rngs)
        self.shortcut = (
            PeriodicConv(in_features, out_features, spatial_dims, kernel_size=1, rngs=rngs)
            if in_features != out_features
            else None
        )

    def __call__(self, x):
        h = self.conv1(jax.nn.gelu(self.norm1(x)))
        h = self.conv2(jax.nn.gelu(self.norm2(h)))
        skip = x if self.shortcut is None else self.shortcut(x)
        return skip + h


class Upsample(nnx.Module):
    """Nearest-neighbour upsampling by 2 followed by a periodic conv."""

    def __init__(self, features, spatial_dims, *, rngs):
        self.spatial_dims = spatial_dims
        self.conv = PeriodicConv(features, features, spatial_dims, rngs=rngs)

    def __call__(self, x):
        for axis in range(1, 1 + self.spatial_dims):
            x = jnp.repeat(x, 2, axis=axis)
        return self.conv(x)


class UNet(nnx.Module):
    """Modern U-Net, channels-last, for 1D or 2D periodic fields.

    ``hidden_dim`` is the width of the first level; level ``i`` has
    ``hidden_dim * channel_multipliers[i]`` channels and ``blocks_per_level``
    residual blocks. Each spatial size must be divisible by
    ``2 ** (len(channel_multipliers) - 1)``.
    """

    def __init__(self, in_features, out_features, spatial_dims, hidden_dim=64,
                 channel_multipliers: Sequence[int] = (1, 2, 2, 4),
                 blocks_per_level=2, norm_groups=8, *, rngs):
        self.spatial_dims = spatial_dims
        self.levels = len(channel_multipliers)
        widths = [hidden_dim * m for m in channel_multipliers]

        self.lift = PeriodicConv(in_features, widths[0], spatial_dims, rngs=rngs)

        down_blocks, downsamples, skip_widths = [], [], []
        width = widths[0]
        for level, level_width in enumerate(widths):
            blocks = []
            for _ in range(blocks_per_level):
                blocks.append(ResidualBlock(width, level_width, spatial_dims, norm_groups, rngs=rngs))
                width = level_width
                skip_widths.append(width)
            down_blocks.append(nnx.List(blocks))
            if level < self.levels - 1:
                downsamples.append(PeriodicConv(width, width, spatial_dims, stride=2, rngs=rngs))
        self.down_blocks = nnx.List(down_blocks)
        self.downsamples = nnx.List(downsamples)

        self.middle = nnx.List([
            ResidualBlock(width, width, spatial_dims, norm_groups, rngs=rngs),
            ResidualBlock(width, width, spatial_dims, norm_groups, rngs=rngs),
        ])

        up_blocks, upsamples = [], []
        for level in reversed(range(self.levels)):
            blocks = []
            for _ in range(blocks_per_level):
                blocks.append(ResidualBlock(width + skip_widths.pop(), widths[level],
                                            spatial_dims, norm_groups, rngs=rngs))
                width = widths[level]
            up_blocks.append(nnx.List(blocks))
            if level > 0:
                upsamples.append(Upsample(width, spatial_dims, rngs=rngs))
        self.up_blocks = nnx.List(up_blocks)
        self.upsamples = nnx.List(upsamples)

        self.out_norm = _group_norm(width, norm_groups, rngs)
        self.project = PeriodicConv(width, out_features, spatial_dims, rngs=rngs)

    def __call__(self, x):
        factor = 2 ** (self.levels - 1)
        for size in x.shape[1:1 + self.spatial_dims]:
            if size % factor:
                raise ValueError(f"Spatial size {size} is not divisible by {factor} "
                                 f"({self.levels} U-Net levels).")
        h = self.lift(x)
        skips = []
        for level in range(self.levels):
            for block in self.down_blocks[level]:
                h = block(h)
                skips.append(h)
            if level < self.levels - 1:
                h = self.downsamples[level](h)
        for block in self.middle:
            h = block(h)
        for i in range(self.levels):
            for block in self.up_blocks[i]:
                h = block(jnp.concatenate([h, skips.pop()], axis=-1))
            if i < self.levels - 1:
                h = self.upsamples[i](h)
        return self.project(jax.nn.gelu(self.out_norm(h)))


class UNetStepper(FNOStepper):
    """Discrete-time stepper whose one-step map is a modern U-Net.

    Complex states (NLS) are split into real and imaginary channels. With
    ``residual`` the network predicts the increment ``u_{n+1} - u_n``.
    """

    def __init__(
        self,
        temporal_resolution=65,
        spatial_dims=1,
        channels=1,
        complex_valued=False,
        hidden_dim=64,
        channel_multipliers: Sequence[int] = (1, 2, 2, 4),
        blocks_per_level=2,
        norm_groups=8,
        residual=False,
        dt=1.0,
        *,
        rngs,
    ):
        self.complex_valued = complex_valued
        width = channels * (2 if complex_valued else 1)
        self.unet = UNet(width, width, spatial_dims, hidden_dim=hidden_dim,
                         channel_multipliers=tuple(channel_multipliers),
                         blocks_per_level=blocks_per_level, norm_groups=norm_groups,
                         rngs=rngs)
        self.residual = residual
        self.channels = channels
        self.temporal_resolution = temporal_resolution
        self.spatial_dims = spatial_dims
        self.dt = dt

    def step(self, u: jax.Array) -> jax.Array:
        """u: (batch, spatial..., channels) -> the state one step later."""
        x = complex_to_real(u) if self.complex_valued else u
        y = self.unet(x)
        if self.residual:
            y = x + y
        return real_to_complex(y) if self.complex_valued else y
