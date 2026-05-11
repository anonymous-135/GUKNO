from flax import nnx
from jax import random
import jax.numpy as jnp
import jax

def he_complex(key, shape, dtype):
    if dtype == jnp.complex64:
        dtype = jnp.float32
    elif dtype == jnp.complex128:
        dtype = jnp.float64
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")
    key_r, key_theta = random.split(key)
    sigma =1/jnp.sqrt(shape[0])
    r = random.rayleigh(key_r, sigma, shape=shape, dtype=dtype)
    theta = jnp.exp(1j*random.uniform(key_theta, shape, dtype=dtype, minval=-jnp.pi, maxval=jnp.pi))
    return r*theta

def identity(key, shape, dtype):
    if shape[0] == shape[1]:
        return jnp.eye(shape[0], dtype=dtype)
    else:
        return nnx.initializers.orthogonal()(key, shape, dtype)

def he_normal(key, shape, dtype):
    if jnp.issubdtype(dtype, jnp.complexfloating):
        return he_complex(key, shape, dtype)
    else:
        return jax.nn.initializers.he_normal()(key, shape, dtype)

def he_orthogonal(key, shape, dtype=jnp.float32):
    """Orthogonal initializer scaled to He initialization variance."""
    W = nnx.initializers.orthogonal()(key, shape, dtype)
    Var_W = jnp.var(W)
    He_var = 2.0 / shape[0]
    return W * jnp.sqrt(He_var / Var_W)

def get_kernel_init(name):
    kernel_init = {
        "he_normal": he_normal,
        "he_orthogonal": he_orthogonal,
        "orthogonal" : nnx.initializers.orthogonal(),
        "xavier_normal": nnx.initializers.xavier_normal(),
        "identity": identity,
        "zeros": nnx.initializers.zeros,
    }
    return kernel_init[name]
