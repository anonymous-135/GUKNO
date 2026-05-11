from flax import nnx
import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm
import logging

from .hermitian import SkewHermitianMatrix
from .skew_symmetric import SkewSymmetricMatrix


logger = logging.getLogger(__name__)



orthogonal_init = jax.nn.initializers.orthogonal()

def _is_orthogonal(Q):
    n, k = Q.shape
    Id = jnp.eye(k, dtype=Q.dtype)
    # A reasonable eps, but not too large
    eps = 10.0 * n * jnp.finfo(Q.dtype).eps
    return jnp.allclose(Q.conj().T @ Q, Id, atol=eps)

def _make_orthogonal(A):
    """Assume that A is a tall matrix.

    Compute the Q factor s.t. A = QR (A may be complex) and diag(R) is real and non-negative.
    """
    Q, R = jax.lax.linalg.qr(A, full_matrices=False)
    # The diagonal of X is the diagonal of R (which is always real) so we normalise by its signs
    Q *= jnp.sign(jnp.real(jnp.diag(R)))
    return Q

class StiefelExp(nnx.Module):
    def __init__(
            self,
            d_in,
            d_out,
            *,
            rngs,
            param_dtype=jnp.float32,
            dense_parameterization=True,
            ):

        assert d_in <= d_out
        self.d_in = d_in
        self.d_out = d_out

        base_init = orthogonal_init(rngs.params(), (d_out, d_out), param_dtype)

        self.base = nnx.Variable(base_init)

        if jnp.issubdtype(param_dtype, jnp.complexfloating):
            self.skew_matrix = SkewHermitianMatrix(
                d_out,
                rngs=rngs,
                param_dtype=param_dtype,
                zeros_init=True,
                dense_parameterization=dense_parameterization,
            )
        else:
            self.skew_matrix = SkewSymmetricMatrix(d_out, rngs=rngs, param_dtype=param_dtype, zeros_init=True)

    def encode(self, x):
        return x @ self.matrix.T

    def decode(self, x):
        return x @ self.matrix.conj()

    def reanchor(self):
        Q = self.base @ expm(self.skew_matrix.matrix)
        if not _is_orthogonal(Q):
            Q = _make_orthogonal(Q)

        self.base[...] = Q
        self.skew_matrix.zero()

    @property
    def matrix(self):
        return (self.base @ expm(self.skew_matrix.matrix))[:,:self.d_in]

class StiefelCayley(nnx.Module):
    def __init__(
        self,
        d_in,
        d_out,
        *,
        rngs,
        param_dtype=jnp.float32,
        dense_parameterization=True,
    ):
        assert d_in <= d_out
        self.d_in = d_in
        self.d_out = d_out


        base_init = orthogonal_init(rngs.params(), (d_out, d_out), param_dtype)

        self.base = nnx.Variable(base_init)

        if jnp.issubdtype(param_dtype, jnp.complexfloating):
            self.skew_matrix = SkewHermitianMatrix(
                d_out,
                rngs=rngs,
                param_dtype=param_dtype,
                zeros_init=True,
                dense_parameterization=dense_parameterization,
            )
        else:
            self.skew_matrix = SkewSymmetricMatrix(d_out, rngs=rngs, param_dtype=param_dtype, zeros_init=True)

    @property
    def matrix(self):
        S = self.skew_matrix.matrix
        eye = jnp.eye(S.shape[0], dtype=S.dtype)
        return (self.base @ jnp.linalg.solve(eye - 0.5*S, eye + 0.5*S))[:,:self.d_in]

    def encode(self, x):
        return x @ self.matrix.T
    def decode(self, x):
        return x @ self.matrix.conj()

    def reanchor(self):
        S = self.skew_matrix.matrix
        eye = jnp.eye(S.shape[0], dtype=S.dtype)
        Q = self.base @ jnp.linalg.solve(eye - 0.5*S, eye + 0.5*S)

        if not _is_orthogonal(Q):
            Q = _make_orthogonal(Q)

        self.base = Q
        self.skew_matrix.zero()

class StiefelBase(nnx.Module):
    """Orthogonal/unitary matrix parametrized directly on the Stiefel manifold.

    Instead of using exp(skew(A)) or Cayley, this stores the matrix directly
    and relies on a Stiefel manifold optimizer to maintain orthogonality..
    """
    def __init__(
            self,
            d_in,
            d_out,
            *,
            rngs,
            param_dtype=jnp.float32,
            ):
        assert d_in <= d_out
        self.d_in = d_in
        self.d_out = d_out

        # Initialize as a (d_out, d_in) semi-orthogonal matrix on St(d_in, d_out)
        Q = orthogonal_init(rngs.params(), (d_out, d_in), param_dtype)
        self.stiefel = nnx.Param(Q)

    @property
    def matrix(self):
        return self.stiefel.value

    def encode(self, x):
        return x @ self.matrix.T

    def decode(self, x):
        return x @ self.matrix.conj()

    def reanchor(self):
        #the optimizer keeps the matrix on the manifold
        pass


class StiefelMatrix(nnx.Module):
    def __init__(
            self,
            d_in,
            d_out,
            method="exp",
            *,
            rngs,
            param_dtype=jnp.float32,
            dense_parameterization=True,
        ):

        assert d_in <= d_out, "d_in must be less than or equal to d_out"
        self.d_in = d_in
        self.d_out = d_out

        logger.info("Stiefel matrix using method: %s", method)

        if method == "exp":
            self.q = StiefelExp(
                d_in,
                d_out,
                rngs=rngs,
                param_dtype=param_dtype,
                dense_parameterization=dense_parameterization,
            )
        elif method == "cayley":
            self.q = StiefelCayley(
                d_in,
                d_out,
                rngs=rngs,
                param_dtype=param_dtype,
                dense_parameterization=dense_parameterization,
            )
        elif method == "pogo" or method == "muon":
            self.q = StiefelBase(
                d_in,
                d_out,
                rngs=rngs,
                param_dtype=param_dtype,
            )
        else:
            raise ValueError(f"Unknown method {method}")

    @property
    def matrix(self):
        return self.q.matrix

    def __call__(self, x):
        return self.encode(x)

    def encode(self, x):
        return self.q.encode(x)

    def decode(self, x):
        return self.q.decode(x)

    def reanchor(self):
        self.q.reanchor()
