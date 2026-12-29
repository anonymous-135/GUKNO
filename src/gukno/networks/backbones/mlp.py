from flax import nnx
import jax
import jax.numpy as jnp

from gukno.utils.kernel_inits import get_kernel_init
from gukno.utils.activation_fns import get_activation_fn

default_kernel_init = get_kernel_init("orthogonal")
default_activation = get_activation_fn("gelu")

class Block(nnx.Module):
    """One block of the MLP."""
    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rngs,
        kernel_init = default_kernel_init,
        activation = default_activation,
        dropout  = 0.0,
        complex_weights = False,
        skip_connection = False
        ):
        self.linear = nnx.Linear(in_features, out_features, rngs=rngs, kernel_init=kernel_init, param_dtype=jnp.complex64 if complex_weights else jnp.float32)
        self.dropout = nnx.Dropout(dropout, rngs=rngs)
        self.use_skip_connection = skip_connection and in_features == out_features
        if skip_connection:
            self.skip_params = nnx.Param(jnp.ones(in_features))
        self.activation =  activation

    def __call__(self, x):
        x = self.linear(x)
        if self.use_skip_connection:
            x = x + x * self.skip_params
        x = self.dropout(x)
        return self.activation(x)

class MLP(nnx.Module):
    """A simple MLP."""
    def __init__(
        self,
        in_features,
        out_features,
        hidden_dim,
        num_layers,
        *,
        rngs,
        kernel_init = default_kernel_init,
        activation = default_activation,
        final_activation = False,
        dropout = 0.0,
        complex_weights = False,
        complex_input = False,
        complex_output = False,
        skip_connection = False,
        ):

        param_dtype = jnp.complex64 if complex_weights else jnp.float32

        if complex_weights or complex_input or complex_output:
            activation = get_activation_fn("c_gelu")

        self.complex_output = complex_output

        self.num_blocks = num_layers-2 # the number of hidden layers, not counting the first or last

        self.use_hidden_layers = self.num_blocks >= 1
        if self.use_hidden_layers:
            @nnx.split_rngs(splits=self.num_blocks)
            @nnx.vmap(in_axes=(0,), out_axes=0)
            def create_block(rngs: nnx.Rngs):
                return Block(hidden_dim, hidden_dim, rngs=rngs, kernel_init=kernel_init, activation=activation, dropout=dropout, complex_weights=complex_weights, skip_connection=skip_connection)
            self.hidden_layers = create_block(rngs)

        self.first_layer = Block(in_features, hidden_dim, rngs=rngs, kernel_init=kernel_init, activation=activation, dropout=dropout, complex_weights=complex_weights)
        self.last_layer = nnx.Linear(hidden_dim, out_features, rngs=rngs, kernel_init=kernel_init, param_dtype=param_dtype)
        self.final_activation = activation if final_activation else nnx.identity

    def __call__(self, x):
        x = self.first_layer(x)
        if self.use_hidden_layers:
            @nnx.scan(in_axes=(nnx.Carry, 0), out_axes=nnx.Carry)
            def forward(x, model):
                return model(x)
            x = forward(x, self.hidden_layers)
        x = self.last_layer(x)
        x = self.final_activation(x)
        if not self.complex_output:
            x = x.real
        return x

    def first_layer_parameters(self):
        """The kernel and bias of the first layer."""
        return self.first_layer.linear.kernel[...], self.first_layer.linear.bias[...]

    def forward_from_preactivation(self, preactivation):
        """Apply the rest of the network to the first layer's linear output.

        This uses plain array operations, unlike ``__call__``, which scans over
        the hidden layers with NNX and so cannot run inside a raw JAX transform
        such as ``jax.jvp``. Splitting the first layer lets a caller evaluate the
        part of its input that is shared between many points only once.
        """
        if self.first_layer.dropout.rate != 0.0 or self.first_layer.use_skip_connection:
            raise NotImplementedError("Dropout and skip connections are not supported.")
        activation = self.first_layer.activation
        x = activation(preactivation)
        if self.use_hidden_layers:
            if self.hidden_layers.dropout.rate != 0.0 or self.hidden_layers.use_skip_connection:
                raise NotImplementedError("Dropout and skip connections are not supported.")
            linear = self.hidden_layers.linear

            def block(x, parameters):
                kernel, bias = parameters
                return activation(x @ kernel + bias), None

            # Keep this a scan. Unrolling the layers is faster, but on an RTX 5090
            # it made third derivatives of a large batch inaccurate (relative
            # error 1e-3 rather than 1e-6), although every matrix product asked
            # for full precision.
            x, _ = jax.lax.scan(block, x, (linear.kernel[...], linear.bias[...]))
        x = x @ self.last_layer.kernel[...] + self.last_layer.bias[...]
        x = self.final_activation(x)
        if not self.complex_output:
            x = x.real
        return x

    def apply_arrays(self, x):
        """``self(x)`` through plain array operations; see above."""
        kernel, bias = self.first_layer_parameters()
        return self.forward_from_preactivation(x @ kernel + bias)
