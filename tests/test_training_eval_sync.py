from flax import nnx
import jax
import jax.numpy as jnp
import optax

from gukno.training.loop import sync_eval_model
from gukno.utils.optimizers import get_optimizer_eval_params


def test_sync_eval_model_copies_trained_parameters():
    model = nnx.Linear(2, 2, rngs=nnx.Rngs(0))
    eval_model = nnx.merge(*nnx.split(model))
    model.kernel[...] = jnp.full_like(model.kernel[...], 7.0)

    sync_eval_model(model, eval_model)

    assert jnp.array_equal(eval_model.kernel[...], model.kernel[...])


def test_sync_eval_model_uses_schedule_free_evaluation_parameters():
    model = nnx.Linear(2, 2, rngs=nnx.Rngs(0))
    eval_model = nnx.merge(*nnx.split(model))
    learning_rate = 0.1
    optimizer = nnx.Optimizer(
        model,
        optax.contrib.schedule_free(
            optax.sgd(learning_rate),
            learning_rate,
        ),
        wrt=nnx.Param,
    )

    for _ in range(4):
        gradients = jax.tree.map(
            jnp.ones_like,
            nnx.state(model, nnx.Param),
        )
        optimizer.update(model, gradients)

    online_params = nnx.to_pure_dict(nnx.state(model, nnx.Param))
    expected_eval_params = get_optimizer_eval_params(optimizer, model)
    sync_eval_model(model, eval_model, optimizer)
    actual_eval_params = nnx.to_pure_dict(nnx.state(eval_model, nnx.Param))

    assert not jnp.array_equal(
        expected_eval_params["kernel"],
        online_params["kernel"],
    )
    assert jax.tree.all(
        jax.tree.map(jnp.array_equal, actual_eval_params, expected_eval_params)
    )
