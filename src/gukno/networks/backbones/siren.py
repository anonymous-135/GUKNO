from flax import nnx
import jax
import jax.numpy as jnp
from jax import random

def siren_init(omega_0, is_first=False):
    def init(key, shape, dtype=jnp.float32):
        in_features = shape[0]
        if is_first:
            bound = 1 / in_features
        else:
            bound = jnp.sqrt(6 / in_features) / omega_0

        if jnp.issubdtype(dtype, jnp.complexfloating):
            real_dtype = jnp.float32 if dtype == jnp.complex64 else jnp.float64
            key_real, key_imag = random.split(key)
            component_bound = bound / jnp.sqrt(2.0)
            real = random.uniform(
                key_real, shape, real_dtype, minval=-component_bound, maxval=component_bound
            )
            imag = random.uniform(
                key_imag, shape, real_dtype, minval=-component_bound, maxval=component_bound
            )
            return (real + 1j * imag).astype(dtype)

        return random.uniform(key, shape, dtype, minval=-bound, maxval=bound)
    return init

class SirenBlock(nnx.Module):
    def __init__(
        self,
        in_features,
        out_features,
        w0=30.0,
        is_first=False,
        complex_input = False,
        complex_weights = False,
        *,
        rngs
    ):

        if complex_weights or complex_input:
            self.activation = lambda x : jnp.sin(x.real) + 1j * jnp.sin(x.imag)
        else:
            self.activation = jnp.sin

        self.w0 = w0
        self.linear = nnx.Linear(
            in_features,
            out_features,
            kernel_init=siren_init(w0, is_first),
            param_dtype=jnp.complex64 if complex_weights else jnp.float32,
            rngs=rngs,
        )

    def __call__(self, x):
        linear = self.linear(x)
        # A fused GPU scan can choose a different low-precision matmul path
        # here than the corresponding unfused Linear call.  SIREN multiplies
        # that error by ``w0`` before applying a periodic activation, so tiny
        # differences can become an entirely different phase.  Keeping the
        # Linear output as an optimization boundary makes CPU, direct-GPU,
        # and scan-GPU evaluation agree.
        linear = jax.lax.optimization_barrier(linear)
        return self.activation(self.w0 * linear)

class Siren(nnx.Module):
    """Siren network implementation."""
    def __init__(
        self,
        in_features,
        out_features,
        hidden_dim,
        num_layers,
        *,
        rngs,
        w0=30.0,
        w0_initial=30.0,
        complex_weights = False,
        complex_input = False,
        complex_output = False,
        ):

        #assert num_layers >= 2, "Siren must have at least 3 layers"

        self.complex_output = complex_output

        self.num_blocks = num_layers - 2

        # First layer
        self.first_layer = SirenBlock(
            in_features,
            hidden_dim,
            w0=w0_initial,
            is_first=True,
            complex_input = complex_input,
            complex_weights = complex_weights,
            rngs=rngs,
        )

        # Hidden layers
        self.use_hidden_layers = self.num_blocks >= 1
        if self.use_hidden_layers:
            @nnx.split_rngs(splits=self.num_blocks)
            @nnx.vmap(in_axes=(0,), out_axes=0)
            def create_block(rngs: nnx.Rngs):
                return SirenBlock(
                    hidden_dim,
                    hidden_dim,
                    w0=w0,
                    is_first=False,
                    complex_input = complex_input,
                    complex_weights = complex_weights,
                    rngs=rngs,
                )

            self.hidden_layers = create_block(rngs)

        # Last layer
        self.last_layer = nnx.Linear(
            hidden_dim,
            out_features,
            kernel_init=siren_init(w0, is_first=False),
            param_dtype=jnp.complex64 if complex_weights else jnp.float32,
            rngs=rngs
        )

    def __call__(self, x):
        x = self.first_layer(x)
        if self.use_hidden_layers:
            @nnx.scan(in_axes=(nnx.Carry, 0), out_axes=nnx.Carry)
            def forward(x, model):
                return model(x)
            x = forward(x, self.hidden_layers)
        x = self.last_layer(x)
        if not self.complex_output:
            x = x.real
        return x
