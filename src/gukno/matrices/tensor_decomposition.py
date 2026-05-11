import tensorly as tl
tl.set_backend('jax')
from tensorly.decomposition import parafac, tucker
from flax import nnx
import jax.numpy as jnp

from gukno.utils.kernel_inits import get_kernel_init

default_kernel_init = get_kernel_init("orthogonal")

class CP(nnx.Module):
    def __init__(self, shape, rank=0.5, *, rngs, kernel_init=default_kernel_init, param_dtype=jnp.float32):
        kernel_key = rngs.params()
        kernel = kernel_init(kernel_key, shape, param_dtype)
        weights, factors = parafac(kernel, rank=rank)
        self.weights = nnx.Param(weights)
        self.factors = [nnx.Param(f) for f in factors]

    def __call__(self):
        return tl.cp_to_tensor((self.weights, self.factors))

class Tucker(nnx.Module):
    def __init__(self, shape, rank=0.5, *, rngs, kernel_init=default_kernel_init, param_dtype=jnp.float32):
        kernel_key = rngs.params()
        kernel = kernel_init(kernel_key, shape, param_dtype)
        weights, factors = tucker(kernel, rank=rank)
        self.core = nnx.Param(weights)
        self.factors = [nnx.Param(f) for f in factors]

    def __call__(self):
        return tl.tucker_to_tensor((self.core, self.factors))