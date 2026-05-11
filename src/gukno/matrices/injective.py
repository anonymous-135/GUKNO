from flax import nnx
from jax.lax.linalg import triangular_solve
from .cholesky import CholeskyMatrix
from .stiefel import StiefelMatrix
import jax.numpy as jnp
from math import prod

class InjectiveMatrix(nnx.Module):
    """
    A left-invertible layer, parametrized through a QR decomposition.
    The decoding is equivalent to applying the pseudo-inverse of the matrix. 
    """
    def __init__(self, d_in, d_out, *, rngs, **kwargs):
        assert d_in <= d_out, "LeftInvertible requires d_in <= d_out"
        self.Q = StiefelMatrix(d_in, d_out, rngs=rngs, **kwargs)
        self.R = CholeskyMatrix(d_in, rngs=rngs, **kwargs)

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
        L = self.R.matrix # lower triangular
        m = L.shape[0]
        B = self.Q.decode(y) @ L.T

        # two triangular solves
        return triangular_solve(
            L, 
            triangular_solve(
                L,
                B.reshape(-1, m), # flatten batch dims
                transpose_a=True,
                lower=True,
                ),
            conjugate_a=True,
            lower=True,
            ).reshape(B.shape) # restore batch dims
    
    def encode_and_ldj(self, x, ldj):
        x = self.encode(x)
        ldj += prod(x.shape[:-1]) * jnp.sum(jnp.log(jnp.diag(self.R.matrix)))
        return x, ldj
    
    def decode_and_ldj(self, y, ldj):
        y = self.decode(y)
        ldj -= prod(y.shape[:-1]) * jnp.sum(jnp.log(jnp.diag(self.R.matrix)))
        return y, ldj