from __future__ import annotations

import unittest

from flax import nnx
import jax.numpy as jnp
import optax

from gukno.utils.optimizers import _conjugate_gradient_transform
from gukno.utils.train_eval_fns import get_train_eval


class _ComplexScalar(nnx.Module):
    def __init__(self):
        self.value = nnx.Param(jnp.asarray(1.0 + 2.0j, dtype=jnp.complex64))


def _squared_magnitude_loss(model, batch, rng):
    del batch, rng
    loss = (model.value[...] * model.value[...].conj()).real
    return loss, ({"loss": loss}, {"loss": loss})


_squared_magnitude_loss.metrics = ["loss"]


class ComplexGradientTrainingTest(unittest.TestCase):
    def test_training_step_conjugates_complex_gradient_exactly_once(self):
        model = _ComplexScalar()
        tx = optax.chain(
            _conjugate_gradient_transform(),
            optax.sgd(learning_rate=0.1),
        )
        optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
        metrics = nnx.MultiMetric(loss=nnx.metrics.Average("loss"))
        grad_norm = nnx.metrics.Average("grad_norm")
        train_step, _ = get_train_eval(_squared_magnitude_loss)

        initial_loss = float(_squared_magnitude_loss(
            model,
            None,
            nnx.Rngs(0),
        )[0])
        train_step(
            model,
            optimizer,
            metrics,
            grad_norm,
            nnx.Rngs(0),
            batch=None,
        )
        final_loss = float(_squared_magnitude_loss(
            model,
            None,
            nnx.Rngs(0),
        )[0])

        self.assertLess(final_loss, initial_loss)


if __name__ == "__main__":
    unittest.main()
