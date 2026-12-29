import jax
import jax.numpy as jnp

from flax import nnx
from flax.nnx.nn import initializers


Array = jax.Array
Axis = int
Size = int

default_kernel_init = lambda key, shape, dtype: jax.random.normal(key, shape, dtype=dtype)
default_bias_init = initializers.zeros_init()

from gukno.matrices.injective import InjectiveMatrix

from gukno.utils.soft_leaky_relu import soft_leaky_relu, soft_leaky_relu_inv
from gukno.utils.rational_quadratic_spline import RationalQuadraticSpline

class InjectiveLayer(nnx.Module):
    def __init__(
            self,
            d_in,
            d_out,
            *,
            rngs,
            final_layer=False,
            alpha = 0.1,
            param_dtype=jnp.float32,
            **kwargs,
        ):
        assert d_in <= d_out
        self.d_in = d_in
        self.d_out = d_out
        self.weight = InjectiveMatrix(d_in, d_out, rngs=rngs, **kwargs)
        self.bias = nnx.Param(jnp.zeros(d_out, dtype=param_dtype))
        self.alpha = alpha
        self.rqs = RationalQuadraticSpline(rngs=rngs, bins=3, range=3.)
        self.activation = nnx.identity if final_layer else soft_leaky_relu# self.rqs # soft_leaky_relu #self.rqs
        self.activation_inv = nnx.identity if final_layer else soft_leaky_relu_inv# self.rqs.inverse #soft_leaky_relu_inv #self.rqs.inverse

    def __call__(self, x, reverse=False):
        return self.decode(x) if reverse else self.encode(x)

    def encode(self, x):
        return self.activation(self.weight.encode(x) + self.bias)

    def decode(self, y):
        return self.weight.decode(self.activation_inv(y) - self.bias)

class InjectiveNetwork(nnx.Module):
    def __init__(self, d_seq, *, rngs, **kwargs):
        self.d_seq = d_seq
        self.num_layers = len(d_seq)-1
        self.layers = nnx.List([InjectiveLayer(d_seq[i], d_seq[i + 1], rngs=rngs, final_layer=(i==self.num_layers-1), **kwargs) for i in range(len(d_seq) - 1)])

    def __call__(self, x, reverse=False):
        return self.decode(x) if reverse else self.encode(x)

    def encode(self, x):
        for layer in self.layers:
            x = layer.encode(x)
        return x

    def decode(self, x):
        for layer in reversed(self.layers):
            x = layer.decode(x)
        return x


class ZeroPadTruncate(nnx.Module):
    def __init__(self, d_in, d_out, *, rngs=None):
        del rngs
        assert d_in <= d_out
        self.d_in = d_in
        self.d_out = d_out

    def __call__(self, x, reverse=False):
        return self.decode(x) if reverse else self.encode(x)

    def encode(self, x):
        if self.d_in == self.d_out:
            return x
        padding = jnp.zeros((*x.shape[:-1], self.d_out - self.d_in), dtype=x.dtype)
        return jnp.concatenate([x, padding], axis=-1)

    def decode(self, x):
        return x[..., : self.d_in]

    def encode_and_ldj(self, x, ldj):
        return self.encode(x), ldj

    def decode_and_ldj(self, x, ldj):
        return self.decode(x), ldj
