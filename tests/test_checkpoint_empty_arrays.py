"""Checkpoints must survive zero-size parameters.

A 1x1 Cholesky factor has an empty strictly-lower part (shape (0,)), as in the
injective two-layer lift of a scalar field. Orbax refuses to save empty arrays.
"""

from tempfile import TemporaryDirectory

from flax import nnx
import jax.numpy as jnp
import numpy as np
import optax

from gukno.utils.checkpointing import (
    init_checkpoint_manager, load_checkpoint, restore_empty_arrays, save_checkpoint)


class _ModelWithEmptyParam(nnx.Module):
    def __init__(self):
        self.value = nnx.Param(jnp.asarray([1.0, 2.0], dtype=jnp.float32))
        self.lower = nnx.Param(jnp.zeros((0,), dtype=jnp.float32))

    def loss(self):
        return jnp.sum(jnp.square(self.value[...] - 3.0)) + jnp.sum(self.lower[...])


def _optimizer(model):
    return nnx.Optimizer(model, optax.adam(0.1), wrt=nnx.Param)


def _step(model, optimizer):
    optimizer.update(model, nnx.grad(lambda m: m.loss())(model))


def test_checkpoint_roundtrip_with_an_empty_parameter():
    with TemporaryDirectory() as directory:
        manager, _, _ = init_checkpoint_manager(absolute_path=directory, run_name="empty",
                                                save_interval_steps=100)
        model = _ModelWithEmptyParam()
        optimizer = _optimizer(model)
        ema = nnx.EMA(model, decay=0.9, only=nnx.Param)
        for _ in range(3):
            _step(model, optimizer)
            ema.update(model)
        best = nnx.to_pure_dict(nnx.state(model))
        save_checkpoint(manager, model, optimizer, step=100, ema=ema,
                        training_state={"best_model": best, "step": 3}).result()
        expected = np.asarray(model.value[...])
        expected_ema = nnx.to_pure_dict(nnx.state(ema))

        training_state = {}
        restored, restored_optimizer, restored_ema, step, _ = load_checkpoint(
            manager, _ModelWithEmptyParam, _optimizer,
            create_ema=lambda m: nnx.EMA(m, decay=0.9, only=nnx.Param),
            training_state=training_state)
        best_restored = restore_empty_arrays(training_state["best_model"],
                                             nnx.to_pure_dict(nnx.state(_ModelWithEmptyParam())))
        np.testing.assert_array_equal(best_restored["value"], best["value"])
        assert best_restored["lower"].shape == (0,)
        assert step == 100
        np.testing.assert_array_equal(restored.value[...], expected)
        assert restored.lower[...].shape == (0,)
        np.testing.assert_array_equal(
            nnx.to_pure_dict(nnx.state(restored_ema))["params"]["value"], expected_ema["params"]["value"])
        _step(restored, restored_optimizer)  # the optimizer state is usable
        manager.close()
