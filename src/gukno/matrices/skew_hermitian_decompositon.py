import jax
import jax.numpy as jnp
from flax import nnx
from flax.nnx.nn import initializers
from jax import random

from gukno.utils.kernel_inits import get_kernel_init

from gukno.networks.backbones.mlp import MLP
from gukno.networks.backbones.siren import Siren
from .stiefel import StiefelMatrix

default_kernel_init = get_kernel_init("orthogonal")
default_bias_init = initializers.zeros_init()


class SimpleEigvalNetwork(nnx.Module):
    def __init__(
        self,
        out_channels,
        *,
        rngs,
    ):
        self.eigvals = nnx.Param(
            random.uniform(
                rngs.params(), (out_channels,), minval=-jnp.pi, maxval=jnp.pi
            )
        )

    def __call__(self, y):
        return self.eigvals[...]


class MLPEigvalNetwork(nnx.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        hidden_dim,
        num_layers=3,
        spatial_dims=1,
        *,
        rngs,
        complex_weights=False,
        complex_input=True,
        kernel_init=default_kernel_init,
        network_type="mlp",
        w0=30.0,
        w0_initial=30.0,
    ):

        network_cls = Siren if network_type == "siren" else MLP
        network_kwargs = {"kernel_init": kernel_init}
        if network_type == "siren":
            network_kwargs = {"w0": w0, "w0_initial": w0_initial}
        elif network_type != "mlp":
            raise ValueError("eigval_network_type must be 'mlp' or 'siren'.")

        self.mlp = network_cls(
            in_channels,
            out_channels,
            hidden_dim,
            num_layers,
            rngs=rngs,
            complex_weights=complex_weights,
            complex_input=complex_input,
            complex_output=False,
            **network_kwargs,
        )
        self.spatial_dims = spatial_dims

    def __call__(self, y):
        eigvals = self.mlp(y)
        return eigvals


class SkewHermitianDecompositionMatrix(nnx.Module):
    def __init__(
        self,
        dim: int,
        rank=None,  # If None, defaults to dim
        *,
        eigval_network = True,
        spatial_dims=1,
        num_layers=3,
        dtype = None,
        param_dtype = jnp.complex64,
        kernel_init = default_kernel_init,
        rngs,
        method="cayley",
        complex_weights=True,
        complex_input=True,
        eigval_network_type="mlp",
        eigval_w0=30.0,
        eigval_w0_initial=30.0,
        eigval_in_channels=None,
        stiefel_dense_parameterization=True,
    ):
        self.dim = dim
        self.dtype = dtype
        self.param_dtype = param_dtype
        self.kernel_init = kernel_init

        rank = dim if not rank else min(rank, dim)
        self.num_eigvals = rank

        if eigval_network:
            self.eigvals = MLPEigvalNetwork(
                self.dim if eigval_in_channels is None else eigval_in_channels,
                self.num_eigvals,
                self.num_eigvals,
                num_layers=num_layers,
                spatial_dims=spatial_dims,
                rngs=rngs,
                complex_weights=complex_weights,
                complex_input=complex_input,
                kernel_init=kernel_init,
                network_type=eigval_network_type,
                w0=eigval_w0,
                w0_initial=eigval_w0_initial,
            )
        else:
            self.eigvals = SimpleEigvalNetwork(
                self.num_eigvals,
                rngs=rngs,
            )
        self.Q = StiefelMatrix(
            rank,
            dim,
            method=method,
            rngs=rngs,
            param_dtype=param_dtype,
            dense_parameterization=stiefel_dense_parameterization,
        )
