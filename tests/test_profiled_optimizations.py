"""Numerical equivalence checks for reassociations used by the fast paths."""

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gukno.matrices.unitary_decomposition import UnitaryDecompositionMatrix
from gukno.networks.backbones.fno import FNOBlocks
from gukno.utils.msign import msign
from gukno.utils.stiefel_optimizer import stiefel_muon_admm


def _original_delta(w, g, eta, steps, rho=4.0):
    # Scalar ADMM reference, including the final auxiliary update.
    g = g.conj()
    lam = -0.25 * (w.conj().T @ g + g.conj().T @ w)
    aux = g + 2.0 * w @ lam
    omega = jnp.zeros_like(aux)
    eye = jnp.eye(w.shape[1], dtype=w.dtype)
    for _ in range(steps):
        p = w.conj().T @ (omega / rho + aux - g)
        lam = 0.25 * (p + p.conj().T)
        b = g + 2.0 * w @ lam - omega / rho
        prox = 0.5 * (eye + msign(b.conj().T @ b - eye / rho**2))
        aux = (b - msign(b) / rho) @ prox
        omega = omega + rho * (aux - 2.0 * w @ lam - g)
    return msign(w - eta * msign(g + 2.0 * w @ lam)) - w


@pytest.mark.parametrize("steps", [0, 1, 10])
def test_grouped_retractions_match_scalar_updates(steps):
    shapes = [(8, 8), (8, 5), (8, 8)]
    params = [
        jax.nn.initializers.orthogonal()(jax.random.key(i), s, jnp.complex64)
        for i, s in enumerate(shapes)
    ]
    grads = [
        jax.random.normal(jax.random.key(i + 10), s, jnp.complex64)
        for i, s in enumerate(shapes)
    ]
    tx = stiefel_muon_admm(1e-2, steps=steps)
    updates, _ = jax.jit(tx.update)(grads, tx.init(params), params)
    for w, g, delta in zip(params, grads, updates, strict=True):
        expected = _original_delta(w, g, 1e-2, steps)
        np.testing.assert_allclose(delta, expected, rtol=1e-4, atol=1e-6)
        q = w + delta
        np.testing.assert_allclose(q.conj().T @ q, jnp.eye(q.shape[1]), atol=2e-6)


def test_basis_solve_matches_field_solve_and_its_vjp():
    m = UnitaryDecompositionMatrix(
        6, 4, eigval_network=False, rngs=nnx.Rngs(0), method="muon"
    )
    a = jax.random.normal(jax.random.key(123), (6, 6), jnp.complex64)
    m.R.set_gram_matrix(jnp.eye(6) + a @ a.conj().T)
    x = jax.random.normal(jax.random.key(42), (2, 8, 6), jnp.complex64)
    t = jnp.array([0.0, 0.35, 0.7])
    freq = jnp.linspace(-2, 3, 4)
    graph, p, state = nnx.split(m, nnx.Param, ...)

    def apply(p, x, *, reference):
        m = nnx.merge(graph, p, state)
        if not reference:
            return m(x, t, spectral_context=freq)
        modal = m.S.Q.decode(m.R.encode(x))[:, None]
        phase = jnp.exp(1j * t[:, None] * freq)[None, :, None, :]
        return x[:, None] + m.R.decode(m.S.Q.encode(modal * phase - modal))

    out, pullback = jax.vjp(lambda p, x: apply(p, x, reference=False), p, x)
    ref, ref_pullback = jax.vjp(lambda p, x: apply(p, x, reference=True), p, x)
    np.testing.assert_allclose(out, ref, atol=3e-6, rtol=3e-6)
    cotangent = jax.random.normal(jax.random.key(9), out.shape, jnp.complex64)
    for g, r in zip(
        jax.tree.leaves(pullback(cotangent)),
        jax.tree.leaves(ref_pullback(cotangent)),
        strict=True,
    ):
        np.testing.assert_allclose(g, r, rtol=2e-5, atol=1e-5)
    energy = lambda z: jnp.sum(jnp.abs(m.R.encode(z)) ** 2, axis=-1)
    np.testing.assert_allclose(
        energy(out), jnp.broadcast_to(energy(x)[:, None], out.shape[:-1]), rtol=3e-6
    )


@pytest.mark.parametrize("layers", [2, 3, 5])
def test_fno_unroll_preserves_outputs_and_vjp(layers):
    stack = FNOBlocks(
        8,
        (4,),
        layers,
        rngs=nnx.Rngs(0),
        complex_input=True,
        complex_weights=True,
        norm=None,
    )
    x = jax.random.normal(jax.random.key(123), (2, 16, 8), jnp.complex64)
    graph, p, state = nnx.split(stack, nnx.Param, ...)

    @nnx.scan(in_axes=(0, nnx.Carry), out_axes=nnx.Carry)
    def rolled(stack, x):
        return stack.blocks(x)

    def apply(p, x, fn):
        return fn(nnx.merge(graph, p, state, copy=True), x)

    y, vjp = jax.vjp(lambda p, x: apply(p, x, FNOBlocks.__call__), p, x)
    r, ref_vjp = jax.vjp(lambda p, x: apply(p, x, rolled), p, x)
    np.testing.assert_allclose(y, r, rtol=1e-5, atol=1e-6)
    for g, ref in zip(
        jax.tree.leaves(vjp(x)), jax.tree.leaves(ref_vjp(x)), strict=True
    ):
        np.testing.assert_allclose(g, ref, rtol=2e-5, atol=5e-6)


def test_streamed_weighted_moments_match_double_precision_host_reductions():
    from gukno.training.gram_calibration import _pointwise_pass

    class Encoder(nnx.Module):
        spatial_axes = (-2,)

        def encode(self, u):
            return u

    rng = np.random.default_rng(123)
    shape = (5, 7, 8, 4)
    z = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype("complex64")
    weights = rng.uniform(size=shape[:2])
    dataset = [(a[:, 0], a[:, 1:]) for a in (z[:3], z[3:])]
    result = _pointwise_pass(
        Encoder(),
        dataset,
        weights=weights.ravel(),
        lags=(1, 3, 8),
        encode_batch_size=4,
        max_batches=0,
    )
    z = z.astype("complex128")
    grams = np.einsum("ntxc,ntxd->ntcd", z.conj(), z) / shape[2]

    def mean(gs, w):
        return np.einsum("ntcd,nt->cd", gs, w) / w.sum()

    np.testing.assert_allclose(result["gram"], mean(grams, weights), atol=2e-7)
    for part, actual in zip(
        (slice(0, 3), slice(3, None)), result["halves"], strict=True
    ):
        np.testing.assert_allclose(
            actual, mean(grams[:, part], weights[:, part]), atol=2e-7
        )
    assert result["lags"].keys() == {1, 3}
    for lag, (src, tgt) in result["lags"].items():
        w = weights[:, :-lag]
        np.testing.assert_allclose(src, mean(grams[:, :-lag], w), atol=2e-7)
        np.testing.assert_allclose(tgt, mean(grams[:, lag:], w), atol=2e-7)
