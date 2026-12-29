"""Grouped Newton-Schulz Muon matches stock optax Muon."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from gukno.utils.optimizers import (
    _muon_weight_dimension_numbers,
    _muon_with_grouped_newton_schulz,
)

NS_COEFFS = (
    (3955 / 1024, -8306 / 1024, 5008 / 1024),
    (3735 / 1024, -6681 / 1024, 3463 / 1024),
    (3799 / 1024, -6499 / 1024, 3211 / 1024),
    (4019 / 1024, -6385 / 1024, 2906 / 1024),
    (2677 / 1024, -3029 / 1024, 1162 / 1024),
    (2172 / 1024, -1833 / 1024, 682 / 1024),
)


def _params(key, dtype):
    def block(key):
        k = jax.random.split(key, 7)
        draw = lambda k, shape: jax.random.normal(k, shape, dtype)
        return {
            "hidden_layers": {
                "first": {"kernel": draw(k[0], (12, 6))},
                "last": {"kernel": draw(k[1], (6, 12))},
                "skip1": {"kernel": draw(k[2], (12, 12))},
                "skip2": {"kernel": draw(k[3], (12, 12))},
                "spectral": {"kernel": draw(k[4], (4, 12, 12))},
                "bias": draw(k[5], (12,)),
            },
            "lifting": {"kernel": draw(k[6], (6, 12))},
        }

    return {f"block{i}": block(k) for i, k in enumerate(jax.random.split(key, 3))}


def _muon(params, grouped):
    dims = jax.tree.map_with_path(_muon_weight_dimension_numbers, params)
    make = lambda: optax.contrib.muon(
        1e-2,
        ns_coeffs=NS_COEFFS,
        ns_steps=6,
        muon_weight_dimension_numbers=dims,
        weight_decay=1e-4,
        adam_weight_decay=1e-4,
    )
    if grouped:
        with _muon_with_grouped_newton_schulz():
            return make()
    return make()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.complex64])
def test_grouped_newton_schulz_matches_stock_muon(dtype):
    params = _params(jax.random.key(0), dtype)
    stock, grouped = _muon(params, False), _muon(params, True)
    states = [stock.init(params), grouped.init(params)]
    trees = [params, params]
    for step in range(3):
        grads = _params(jax.random.key(step + 1), dtype)
        for i, tx in enumerate((stock, grouped)):
            updates, states[i] = jax.jit(tx.update)(grads, states[i], trees[i])
            trees[i] = optax.apply_updates(trees[i], updates)
    for a, b in zip(jax.tree.leaves(trees[0]), jax.tree.leaves(trees[1])):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=2e-5, atol=2e-6)
    assert jax.tree.structure(states[0]) == jax.tree.structure(states[1])


def test_grouping_reduces_matrix_products():
    params = _params(jax.random.key(0), jnp.complex64)
    grads = _params(jax.random.key(1), jnp.complex64)

    def count(tx):
        state = tx.init(params)
        jaxpr = jax.make_jaxpr(tx.update)(grads, state, params)
        return str(jaxpr).count("dot_general")

    # 3 blocks x 5 hidden kernels -> 5 shape groups (and the original stays
    # usable after the context exits).
    stock, grouped = count(_muon(params, False)), count(_muon(params, True))
    assert grouped < stock
    assert count(_muon(params, False)) == stock
