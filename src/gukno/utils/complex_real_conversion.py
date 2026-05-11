import jax
import jax.numpy as jnp

def complex_to_real(x : jax.Array) -> jax.Array:
    return jnp.concatenate([x.real, x.imag], axis=-1)# x: (..., 2N)

def real_to_complex(x : jax.Array) -> jax.Array:
    N = x.shape[-1] // 2
    return x[..., :N] + 1j * x[..., N:]