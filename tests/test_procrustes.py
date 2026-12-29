from __future__ import annotations

import unittest

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from gukno.matrices.stiefel import StiefelMatrix
from gukno.utils.stiefel_optimizer import stiefel_vectoradam
from gukno.utils.stiefel_optimizer import stiefel_muon_admm
from gukno.utils.optimizers import _conjugate_gradient_transform


def _orthonormal_columns(key, shape, dtype):
    return jax.nn.initializers.orthogonal()(key, shape, dtype)


def _procrustes_solution(matrix):
    """Return the nearest column-orthonormal matrix in Frobenius norm."""
    u, _, vh = jnp.linalg.svd(matrix, full_matrices=False)
    return u @ vh


class POGOProcrustesTest(unittest.TestCase):
    def _run_procrustes(self, dtype):
        key_matrix, key_init = jax.random.split(jax.random.key(7))
        n, p = 8, 3

        if jnp.issubdtype(dtype, jnp.complexfloating):
            def normal(key, shape):
                key_real, key_imag = jax.random.split(key)
                return (
                    jax.random.normal(key_real, shape)
                    + 1j * jax.random.normal(key_imag, shape)
                ).astype(dtype)
        else:
            def normal(key, shape):
                return jax.random.normal(key, shape, dtype=dtype)

        matrix = normal(key_matrix, (n, p))
        optimum = _procrustes_solution(matrix)
        q = _orthonormal_columns(key_init, (n, p), dtype)

        tx = stiefel_vectoradam(learning_rate=3e-2, lam=0.5)
        state = tx.init(q)

        @jax.jit
        def step(q, state):
            loss, grad = jax.value_and_grad(
                lambda value: jnp.mean(jnp.abs(value - matrix) ** 2)
            )(q)
            updates, state = tx.update(grad, state, q)
            return optax.apply_updates(q, updates), state, loss

        initial_loss = float(jnp.mean(jnp.abs(q - matrix) ** 2))
        for _ in range(1_000):
            q, state, loss = step(q, state)

        gram = q.conj().T @ q
        final_loss = float(loss)
        distance_to_optimum = float(jnp.linalg.norm(q - optimum))

        optimum_loss = float(jnp.mean(jnp.abs(optimum - matrix) ** 2))
        self.assertLess(abs(final_loss - optimum_loss), 2e-4)
        self.assertLess(distance_to_optimum, 2e-2)
        np.testing.assert_allclose(
            np.asarray(gram),
            np.eye(p),
            rtol=2e-4,
            atol=2e-4,
        )

    def test_rectangular_orthogonal_procrustes(self):
        self._run_procrustes(jnp.float32)

    def test_rectangular_unitary_procrustes(self):
        self._run_procrustes(jnp.complex64)


class _StiefelModel(nnx.Module):
    def __init__(self, method, shape, dtype):
        n, p = shape
        self.q = StiefelMatrix(
            p,
            n,
            method=method,
            param_dtype=dtype,
            rngs=nnx.Rngs(11),
        )

    @property
    def matrix(self):
        return self.q.matrix


class StiefelMethodProcrustesTest(unittest.TestCase):
    def _run_method(self, method, dtype):
        n, p = 6, 3
        matrix = jax.random.normal(jax.random.key(19), (n, p), dtype=jnp.float32)
        if jnp.issubdtype(dtype, jnp.complexfloating):
            imaginary = jax.random.normal(
                jax.random.key(23),
                (n, p),
                dtype=jnp.float32,
            )
            matrix = (matrix + 1j * imaginary).astype(dtype)
        else:
            matrix = matrix.astype(dtype)
        optimum = _procrustes_solution(matrix)
        optimum_loss = float(jnp.mean(jnp.abs(optimum - matrix) ** 2))

        model = _StiefelModel(method, (n, p), dtype)
        if method == "pogo":
            tx = stiefel_vectoradam(learning_rate=3e-2)
            steps = 800
        elif method == "muon":
            tx = stiefel_muon_admm(learning_rate=3e-2, steps=4)
            steps = 300
        else:
            tx = optax.chain(
                _conjugate_gradient_transform(),
                optax.adam(learning_rate=3e-2),
            )
            steps = 500
        optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)

        @nnx.jit
        def step(model, optimizer):
            loss, grads = nnx.value_and_grad(
                lambda current: jnp.mean(
                    jnp.abs(current.matrix - matrix) ** 2
                )
            )(model)
            optimizer.update(model, grads)
            return loss

        for _ in range(steps):
            loss = step(model, optimizer)

        q = model.matrix
        gram = q.conj().T @ q
        final_loss = float(loss)
        distance_to_optimum = float(jnp.linalg.norm(q - optimum))

        self.assertLess(abs(final_loss - optimum_loss), 3e-4)
        self.assertLess(distance_to_optimum, 5e-2)
        np.testing.assert_allclose(
            np.asarray(gram),
            np.eye(p),
            rtol=3e-4,
            atol=3e-4,
        )

    def test_rectangular_orthogonal_methods(self):
        for method in ("exp", "cayley", "pogo", "muon"):
            with self.subTest(method=method):
                self._run_method(method, jnp.float32)

    def test_rectangular_unitary_methods(self):
        for method in ("exp", "cayley", "pogo", "muon"):
            with self.subTest(method=method):
                self._run_method(method, jnp.complex64)


if __name__ == "__main__":
    unittest.main()
