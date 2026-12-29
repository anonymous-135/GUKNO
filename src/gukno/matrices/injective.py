from flax import nnx
from .cholesky import CholeskyMatrix
from .stiefel import StiefelMatrix
import jax.numpy as jnp
from math import prod

class InjectiveMatrix(nnx.Module):
    """
    A left-invertible layer, parametrized through a QR decomposition.
    The decoding is equivalent to applying the pseudo-inverse of the matrix. 
    """
    def __init__(
        self,
        d_in,
        d_out,
        *,
        rngs,
        trainable=False,
        method="cayley",
        dense_parameterization=True,
        **kwargs,
    ):
        assert d_in <= d_out, "LeftInvertible requires d_in <= d_out"
        self.Q = StiefelMatrix(
            d_in,
            d_out,
            rngs=rngs,
            trainable=trainable,
            method=method,
            dense_parameterization=dense_parameterization,
            **kwargs,
        )
        self.R = CholeskyMatrix(
            d_in,
            rngs=rngs,
            trainable=trainable,
            dense_parameterization=dense_parameterization,
            **kwargs,
        )

    def __call__(self, x, ldj=0., decode=False, return_ldj=False):
        if decode:
            if return_ldj:
                return *self.decode_and_ldj(x, ldj), decode, return_ldj
            else:
                return *self.decode(x), decode, return_ldj
        else:
            if return_ldj:
                return *self.encode_and_ldj(x, ldj), decode, return_ldj
            else:
                return *self.encode(x), decode, return_ldj

    def encode(self, x):
        return self.Q.encode(self.R(x))

    def decode(self, y):
        """Apply the exact row-vector left inverse of the injective map.

        Encoding gives ``y = (x @ L) @ Q.T``.  Because ``Q`` has orthonormal
        columns, ``Q.decode(y) = x @ L``; recovering ``x`` therefore requires
        the right triangular solve ``x @ L = projected``.  In particular, no
        conjugation is appropriate here.  The previous normal-equation solve
        happened to agree for real factors but was incorrect once a complex
        Cholesky factor acquired nonzero off-diagonal entries.
        """
        projected = self.Q.decode(y)
        return self.R.decode(projected)
    
    def encode_and_ldj(self, x, ldj):
        x = self.encode(x)
        ldj += prod(x.shape[:-1]) * jnp.sum(jnp.log(jnp.diag(self.R.matrix)))
        return x, ldj
    
    def decode_and_ldj(self, y, ldj):
        y = self.decode(y)
        ldj -= prod(y.shape[:-1]) * jnp.sum(jnp.log(jnp.diag(self.R.matrix)))
        return y, ldj
