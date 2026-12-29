from flax import nnx
import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm
import logging

from .hermitian import SkewHermitianMatrix
from .skew_symmetric import SkewSymmetricMatrix


logger = logging.getLogger(__name__)


STIEFEL_PROJECTION_METHODS = frozenset({"taylor_degree2"})


def project_to_stiefel(
    matrix: jnp.ndarray,
    *,
    method: str = "taylor_degree2",
    iterations: int = 1,
) -> jnp.ndarray:
    """Project a tall matrix toward the column-Stiefel manifold.

    The degree-2 Taylor polynomial approximates ``(X^H X)^(-1/2)`` around
    the identity. It is intended as a cheap cleanup for matrices that are
    already kept close to the manifold by a Stiefel optimizer.
    """
    if method not in STIEFEL_PROJECTION_METHODS:
        raise ValueError(
            f"Unsupported Stiefel projection method {method!r}. Expected one "
            f"of: {sorted(STIEFEL_PROJECTION_METHODS)}."
        )
    if iterations < 1:
        raise ValueError("Stiefel projection iterations must be positive.")
    if matrix.ndim != 2:
        raise ValueError("Stiefel projection requires a rank-2 matrix.")
    if matrix.shape[0] < matrix.shape[1]:
        raise ValueError("Stiefel projection requires a tall or square matrix.")

    with jax.default_matmul_precision("highest"):
        identity = jnp.eye(matrix.shape[1], dtype=matrix.dtype)
        projected = matrix
        for _ in range(iterations):
            gram_error = projected.conj().T @ projected - identity
            # Horner form of I - 1/2 Z + 3/8 Z^2, where Z = X^H X - I.
            inverse_sqrt = identity + gram_error @ (
                -0.5 * identity + 0.375 * gram_error
            )
            projected = projected @ inverse_sqrt
    return projected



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
            trainable=True,
            ):
        assert d_in <= d_out
        self.d_in = d_in
        self.d_out = d_out

        # Initialize as a (d_out, d_in) semi-orthogonal matrix on St(d_in, d_out)
        Q = orthogonal_init(rngs.params(), (d_out, d_in), param_dtype)
        self.stiefel = nnx.Param(Q) if trainable else nnx.Variable(Q)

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

    def project(self, *, method="taylor_degree2", iterations=1):
        self.stiefel[...] = project_to_stiefel(
            self.stiefel[...],
            method=method,
            iterations=iterations,
        )


def count_direct_stiefel_matrices(module: nnx.Module) -> int:
    """Count directly parameterized Stiefel matrices in an NNX graph."""
    return sum(
        isinstance(node, StiefelBase)
        for _, node in nnx.iter_graph(module)
    )


_project_to_stiefel_jit = jax.jit(
    project_to_stiefel,
    static_argnames=("method", "iterations"),
)


def project_stiefel_matrices(
    module: nnx.Module,
    method: str = "taylor_degree2",
    iterations: int = 1,
) -> None:
    """Project direct Stiefel matrices without tracing unrelated model state.

    JIT-compiling this function as an NNX graph transform makes every model
    variable an input/output of the projection executable. Large rollout
    models can then produce enormous buffer schedules even though the actual
    matrices are small. Compile only the pure rank-2 array operation instead.
    """
    projected_values = []
    nodes = []
    for _, node in nnx.iter_graph(module):
        if isinstance(node, StiefelBase):
            nodes.append(node)
            projected_values.append(
                _project_to_stiefel_jit(
                    node.stiefel[...],
                    method=method,
                    iterations=iterations,
                )
            )

    # Surface projection errors at their source and avoid handing Orbax a
    # pending whole-device computation when it snapshots the model.
    jax.block_until_ready(projected_values)
    for node, projected in zip(nodes, projected_values, strict=True):
        node.stiefel[...] = projected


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
            trainable=True,
        ):

        assert d_in <= d_out, "d_in must be less than or equal to d_out"
        self.d_in = d_in
        self.d_out = d_out

        logger.info("Stiefel matrix using method: %s", method)

        if not trainable:
            self.q = StiefelBase(
                d_in,
                d_out,
                rngs=rngs,
                param_dtype=param_dtype,
                trainable=False,
            )
        elif method == "exp":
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
