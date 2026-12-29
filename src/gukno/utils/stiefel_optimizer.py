"""
https://www.arxiv.org/abs/2602.14656

Proximal One-step Geometric Orthoptimizer (Algorithm 1)

Keeps parameters on the Stiefel manifold St(p,n) by:
1. Computing base optimizer direction from Euclidean gradient
2. Projecting to Riemannian gradient via Skew map
3. Taking an intermediate step
4. Retracting back to the manifold via a first-order proximal correction

Supports SGD and VectorAdam as base optimizers.
Also includes a Muon-ADMM style manifold update.
"""

import jax
import jax.numpy as jnp
import optax
from typing import Any, NamedTuple, Union
from optax._src import base
from .msign import msign
from chex import assert_rank


def _jax_euclidean_gradient(gradient):
    """Convert JAX's complex derivative convention to a descent direction."""
    return jnp.conj(gradient) if jnp.iscomplexobj(gradient) else gradient


# --------------------------------------------------------------------------- #
#  Quart-root finding for lambda
# --------------------------------------------------------------------------- #

def _solve_optimal_lambda(c, d_mat, e_mat, start_val=0.5, max_iter=5):
    """Finds lambda that minimizes ||C - lambda D + lambda^2 E||_F^2.

    This is equivalent to finding the root of the cubic derivative:
    P'(lambda) = 4||E||^2 lambda^3 - 6<D,E> lambda^2 + 2(||D||^2 + 2<C,E>) lambda - 2<C,D> = 0
    where <A,B> = Re(Tr(A^H B)).
    """
    vdot = lambda a, b: jnp.sum(jnp.conj(a) * b).real

    # P'(lam) = k3 * lam^3 + k2 * lam^2 + k1 * lam + k0
    k3 = 4.0 * vdot(e_mat, e_mat)
    k2 = -6.0 * vdot(d_mat, e_mat)
    k1 = 2.0 * (vdot(d_mat, d_mat) + 2.0 * vdot(c, e_mat))
    k0 = -2.0 * vdot(c, d_mat)

    def body(lam):
        f = k3 * lam**3 + k2 * lam**2 + k1 * lam + k0
        df = 3 * k3 * lam**2 + 2 * k2 * lam + k1
        return jnp.clip(lam - f / (df + 1e-10), 0.0, 1.0)

    # Run few Newton iterations. Cubic is well-behaved near [0, 1].
    return jax.lax.fori_loop(0, max_iter, lambda i, v: body(v), start_val)

# --------------------------------------------------------------------------- #
#  Shared Stiefel retraction (steps 2–8 of Algorithm 1)
# --------------------------------------------------------------------------- #

def _stiefel_retract(g, x, eta, lam, find_root):
    """POGO relative gradient + proximal correction for column-Stiefel matrices.

    Args:
        g: Preconditioned gradient from base optimizer.
        x: Current ``(n, p)`` parameter matrix satisfying ``x^H x = I_p``.
        eta: Learning rate.
        lam: Fixed retraction parameter (used if find_root=False).
        find_root: Whether to solve for optimal lambda for each parameter.

    Returns:
        Update delta (x_new - x).
    """
    # POGO is stated for row-orthonormal matrices P. Transposing its relative
    # gradient 0.5 * (P P^H G - P G^H P) to our column convention gives the
    # expression below. On the manifold, X^H X = I and its first term is G.
    # Unlike X @ skew(X^H G), this keeps the normal-complement component that
    # changes a rectangular X's span.
    x_gram = x.conj().T @ x
    relative_gradient = 0.5 * (g @ x_gram - x @ g.conj().T @ x)

    # Step 3: Intermediate step — M = X - η * G_riem
    m = x - eta * relative_gradient
    gram = m.conj().T @ m
    eye = jnp.eye(gram.shape[0], dtype=gram.dtype)
    gram_error = gram - eye

    # Steps 4-7: Find lambda
    if find_root:
        # The endpoint is M - lambda M C, where C = M^H M - I. Its column
        # Gram error is C - lambda D + lambda^2 E. Work with p x p matrices:
        # M M^H - I_n cannot vanish for a tall column-Stiefel matrix.
        d_mat = gram @ gram_error + gram_error @ gram
        e_mat = gram_error @ gram @ gram_error
        lam_eff = _solve_optimal_lambda(gram_error, d_mat, e_mat)
    else:
        lam_eff = lam

    # Step 8: X_new = M + lambda (I - M M^H) M. Associate the products as
    # M @ (I - M^H M), avoiding an unnecessary n x n matrix for n >= p.
    x_new = m - lam_eff * (m @ gram_error)

    return x_new - x


# --------------------------------------------------------------------------- #
#  Muon-ADMM manifold update
# --------------------------------------------------------------------------- #

def _muon_admm_retract(g, x, eta, steps, rho):
    """One Muon-ADMM style manifold step as an Optax update delta.

    For matrix leaves, runs the ADMM inner loop in the tangent/proximal form and
    retracts with matrix sign. For non-matrix leaves, falls back to SGD.
    """
    assert_rank(x, 2)

    transpose = x.shape[0] < x.shape[1]
    w = x.T if transpose else x
    grad = g.T if transpose else g

    lam0 = -0.25 * (w.conj().T @ grad + grad.conj().T @ w)
    x_aux0 = grad + 2.0 * w @ lam0
    omega0 = jnp.zeros_like(x_aux0)

    def multiplier(x_aux, omega):
        p = w.conj().T @ (omega / rho + x_aux - grad)
        return 0.25 * (p + p.conj().T)

    def body(carry, _):
        x_aux, omega = carry
        normal = 2.0 * w @ multiplier(x_aux, omega)
        b = grad + normal - omega / rho
        eye = jnp.eye(b.shape[1], dtype=b.dtype)
        p_pos = 0.5 * (eye + msign(b.conj().T @ b - eye / rho**2))
        x_aux = (b - msign(b) / rho) @ p_pos
        omega = omega + rho * (x_aux - normal - grad)
        return (x_aux, omega), None

    # The final direction needs only the last multiplier, not the two
    # expensive polar factors for auxiliary variables that are never read.
    lam_final = lam0
    if steps > 0:
        (x_aux, omega), _ = jax.lax.scan(body, (x_aux0, omega0), length=steps - 1)
        lam_final = multiplier(x_aux, omega)
    direction = msign(grad + 2.0 * w @ lam_final)
    w_new = msign(w - eta * direction)
    x_new = w_new.T if transpose else w_new  # ty:ignore[unresolved-attribute]
    return x_new - x


# --------------------------------------------------------------------------- #
#  SGD base optimizer
# --------------------------------------------------------------------------- #

class StiefelSGDState(NamedTuple):
    """State for the Stiefel SGD optimizer."""
    count: jnp.ndarray

def stiefel_sgd(
    learning_rate: Union[float, optax.Schedule] = 1e-2,
    lam: float = 0.5,
    find_root: bool = False,
    conjugate_gradient: bool = True,
) -> base.GradientTransformation:
    """Proximal One-step Geometric Orthoptimizer with SGD base.

    Args:
        learning_rate: A scalar or a schedule for the learning rate.
        lam: Fixed retraction parameter. Only used if `find_root` is False.
        find_root: If True, solves for the optimal lambda for each parameter
            to minimize the orthogonality error. If False, uses the fixed `lam`.
    """

    if callable(learning_rate) and not isinstance(learning_rate, (int, float)):
        lr_fn = learning_rate
    else:
        lr_fn = lambda _: learning_rate

    def init_fn(params):
        return StiefelSGDState(count=jnp.zeros([], jnp.int32))

    def update_fn(updates, state, params=None):
        if params is None:
            raise ValueError("stiefel_sgd requires params to be passed to update.")
        eta = lr_fn(state.count)
        gradient_fn = (
            _jax_euclidean_gradient
            if conjugate_gradient
            else lambda gradient: gradient
        )
        new_updates = jax.tree.map(
            lambda grad, x: _stiefel_retract(
                gradient_fn(grad),
                x,
                eta,
                lam,
                find_root,
            ),
            updates, params,
        )
        return new_updates, StiefelSGDState(count=state.count + 1)

    return base.GradientTransformation(init_fn, update_fn)


# --------------------------------------------------------------------------- #
#  VectorAdam base optimizer
# --------------------------------------------------------------------------- #

class StiefelVectorAdamState(NamedTuple):
    """State for the Stiefel VectorAdam optimizer."""
    count: jnp.ndarray
    exp_avg: Any      # first moment
    exp_avg_sq: Any   # second moment

def stiefel_vectoradam(
    learning_rate: Union[float, optax.Schedule] = 1e-2,
    betas: tuple = (0.9, 0.999),
    eps: float = 1e-8,
    lam: float = 0.5,
    find_root: bool = False,
    conjugate_gradient: bool = True,
) -> base.GradientTransformation:
    """Proximal One-step Geometric Orthoptimizer with VectorAdam base.

    Args:
        learning_rate: A scalar or a schedule for the learning rate.
        betas: A tuple of (beta1, beta2) for the Adam moments.
        eps: A small constant for numerical stability.
        lam: Fixed retraction parameter. Only used if `find_root` is False.
        find_root: If True, solves for the optimal lambda for each parameter
            to minimize the orthogonality error. If False, uses the fixed `lam`.
    """

    if callable(learning_rate) and not isinstance(learning_rate, (int, float)):
        lr_fn = learning_rate
    else:
        def lr_fn(_):
            return learning_rate

    beta1, beta2 = betas

    def init_fn(params):
        exp_avg = jax.tree.map(jnp.zeros_like, params)
        exp_avg_sq = jax.tree.map(
            lambda p: jnp.zeros(p.shape[:-2], dtype=p.dtype), params
        )
        return StiefelVectorAdamState(
            count=jnp.zeros([], jnp.int32),
            exp_avg=exp_avg,
            exp_avg_sq=exp_avg_sq,
        )

    def update_fn(updates, state, params=None):
        if params is None:
            raise ValueError("stiefel_vectoradam requires params to be passed to update.")

        count = state.count + 1
        eta = lr_fn(count)
        gradient_fn = (
            _jax_euclidean_gradient
            if conjugate_gradient
            else lambda gradient: gradient
        )
        euclidean_updates = jax.tree.map(gradient_fn, updates)

        # Update moments
        new_exp_avg = jax.tree.map(
            lambda m, g: beta1 * m + (1 - beta1) * g,
            state.exp_avg, euclidean_updates,
        )
        new_exp_avg_sq = jax.tree.map(
            lambda m, g: beta2 * m + (1 - beta2) * jnp.sum((g.conj() * g).real, axis=(-1, -2)),
            state.exp_avg_sq, euclidean_updates,
        )

        bias_correction1 = 1 - beta1 ** count
        bias_correction2 = 1 - beta2 ** count
        step_size = 1.0 / bias_correction1

        def vectoradam_direction(m1, m2):
            denom = (jnp.sqrt(m2) / (jnp.sqrt(bias_correction2) * step_size) + eps / step_size)
            for _ in range(m1.ndim - m2.ndim):
                denom = jnp.expand_dims(denom, -1)
            return m1 / denom

        preconditioned = jax.tree.map(vectoradam_direction, new_exp_avg, new_exp_avg_sq)

        new_updates = jax.tree.map(
            lambda g, x: _stiefel_retract(g, x, eta, lam, find_root),
            preconditioned, params,
        )

        new_state = StiefelVectorAdamState(count=count, exp_avg=new_exp_avg, exp_avg_sq=new_exp_avg_sq)
        return new_updates, new_state

    return base.GradientTransformation(init_fn, update_fn)


# --------------------------------------------------------------------------- #
#  Muon-ADMM optimizer
# --------------------------------------------------------------------------- #

class StiefelMuonADMMState(NamedTuple):
    """State for the Stiefel Muon-ADMM optimizer."""
    count: jnp.ndarray


def stiefel_muon_admm(
    learning_rate: Union[float, optax.Schedule] = 1e-2,
    steps: int = 10,
    rho: float = 4.0,
    conjugate_gradient: bool = True,
) -> base.GradientTransformation:
    """Muon-ADMM style Stiefel optimizer as an Optax transformation.

    Args:
        learning_rate: A scalar or a schedule for the learning rate.
        steps: Number of ADMM inner updates per outer optimization step.
        rho: ADMM penalty parameter.
    """

    if callable(learning_rate) and not isinstance(learning_rate, (int, float)):
        lr_fn = learning_rate
    else:
        lr_fn = lambda _: learning_rate

    def init_fn(params):
        del params
        return StiefelMuonADMMState(count=jnp.zeros([], jnp.int32))

    def update_fn(updates, state, params=None):
        if params is None:
            raise ValueError("stiefel_muon_admm requires params to be passed to update.")

        eta = lr_fn(state.count)
        gradient_fn = (
            _jax_euclidean_gradient
            if conjugate_gradient
            else lambda gradient: gradient
        )
        # Glow mixing matrices have identical shapes. Batch their independent
        # retractions without changing the optimizer state or module layout.
        gradients, tree = jax.tree.flatten(updates)
        matrices = tree.flatten_up_to(params)
        groups = {}
        for i, matrix in enumerate(matrices):
            groups.setdefault((matrix.shape, matrix.dtype), []).append(i)

        def retract(g, x):
            return _muon_admm_retract(gradient_fn(g), x, eta, steps, rho)

        deltas = [None] * len(matrices)
        for indices in groups.values():
            if len(indices) == 1:
                i, = indices
                deltas[i] = retract(gradients[i], matrices[i])
            else:
                batch = jax.vmap(retract)(
                    jnp.stack([gradients[i] for i in indices]),
                    jnp.stack([matrices[i] for i in indices]),
                )
                for i, delta in zip(indices, batch, strict=True):
                    deltas[i] = delta
        new_updates = tree.unflatten(deltas)
        return new_updates, StiefelMuonADMMState(count=state.count + 1)

    return base.GradientTransformation(init_fn, update_fn)
