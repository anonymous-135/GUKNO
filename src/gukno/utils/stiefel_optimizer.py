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
    """Riemannian gradient + proximal retraction (steps 2-8 of Algorithm 1).

    Args:
        g: Preconditioned gradient from base optimizer.
        x: Current parameter matrix on St(p,n).
        eta: Learning rate.
        lam: Fixed retraction parameter (used if find_root=False).
        find_root: Whether to solve for optimal lambda for each parameter.

    Returns:
        Update delta (x_new - x).
    """
    # Step 2: Riemannian gradient — G = X @ Skew(X^H @ G)
    xhg = x.conj().T @ g
    skew = (xhg - xhg.conj().T) * 0.5
    g_riem = x @ skew

    # Step 3: Intermediate step — M = X - η * G_riem
    m = x - eta * g_riem

    # Steps 4-7: Find lambda
    if find_root:
        # P(lambda) = ||C - lambda D + lambda^2 E||^2
        # C = M M^H - I
        # D = M M^H C + C M M^H
        # E = C M M^H C
        mmh = m @ m.conj().T
        c_mat = mmh - jnp.eye(mmh.shape[0], dtype=mmh.dtype)
        d_mat = mmh @ c_mat + c_mat @ mmh
        e_mat = c_mat @ mmh @ c_mat

        lam_eff = _solve_optimal_lambda(c_mat, d_mat, e_mat)
    else:
        lam_eff = lam

    # Step 8: Retraction — X_new = M + λ(I - M M^H) M = M - λ C M
    c_mat = m @ m.conj().T - jnp.eye(m.shape[0], dtype=m.dtype)
    x_new = m - lam_eff * (c_mat @ m)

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

    def body(carry, _):
        lam_cur, x_aux_cur, omega_cur = carry
        p = w.conj().T @ (omega_cur / rho + x_aux_cur - grad)
        lam_upd = 0.25 * (p + p.conj().T)

        b = grad + 2.0 * w @ lam_upd - omega_cur / rho

        eye = jnp.eye(b.shape[1], dtype=b.dtype)
        p_pos = 0.5 * (eye + msign(b.conj().T @ b - (1.0 / (rho**2)) * eye))  # ty:ignore[unsupported-operator]
        x_aux_upd = (b - (1.0 / rho) * msign(b)) @ p_pos

        omega_upd = omega_cur + rho * (x_aux_upd - 2.0 * w @ lam_upd - grad)
        return (lam_upd, x_aux_upd, omega_upd), None

    (lam_final, _, _), _ = jax.lax.scan(body, (lam0, x_aux0, omega0), length=steps)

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
        new_updates = jax.tree.map(
            lambda grad, x: _stiefel_retract(grad, x, eta, lam, find_root),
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

        # Update moments
        new_exp_avg = jax.tree.map(
            lambda m, g: beta1 * m + (1 - beta1) * g,
            state.exp_avg, updates,
        )
        new_exp_avg_sq = jax.tree.map(
            lambda m, g: beta2 * m + (1 - beta2) * jnp.sum((g.conj() * g).real, axis=(-1, -2)),
            state.exp_avg_sq, updates,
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
        new_updates = jax.tree.map(
            lambda grad, x: _muon_admm_retract(grad, x, eta, steps, rho),
            updates,
            params,
        )
        return new_updates, StiefelMuonADMMState(count=state.count + 1)

    return base.GradientTransformation(init_fn, update_fn)
