from __future__ import annotations

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gukno.networks.backbones.mlp import MLP


@pytest.mark.parametrize("num_layers", [2, 3, 5])
@pytest.mark.parametrize("complex_weights", [False, True])
def test_array_forward_matches_the_module(num_layers, complex_weights):
    mlp = MLP(
        6,
        3,
        8,
        num_layers,
        activation=jnp.tanh,
        complex_weights=complex_weights,
        rngs=nnx.Rngs(0),
    )
    x = jax.random.normal(jax.random.key(1), (4, 6))
    if complex_weights:
        x = x + 1j * jax.random.normal(jax.random.key(2), (4, 6))

    np.testing.assert_allclose(mlp.apply_arrays(x), mlp(x), rtol=1e-5, atol=1e-6)


def test_array_forward_works_inside_raw_jax_transforms():
    mlp = MLP(3, 2, 8, 5, activation=jnp.tanh, rngs=nnx.Rngs(0))

    def loss(mlp):
        return jnp.sum(jax.vmap(jax.jacfwd(mlp.apply_arrays))(jnp.ones((4, 3))) ** 2)

    gradients = nnx.jit(nnx.grad(loss))(mlp)
    assert all(
        np.all(np.isfinite(leaf)) for leaf in jax.tree.leaves(nnx.to_pure_dict(gradients))
    )


def test_array_forward_rejects_dropout():
    mlp = MLP(3, 2, 8, 4, dropout=0.1, rngs=nnx.Rngs(0))

    with pytest.raises(NotImplementedError):
        mlp.apply_arrays(jnp.ones(3))
