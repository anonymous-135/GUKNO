from __future__ import annotations

import unittest

import jax.numpy as jnp

from examples.utils.evaluation import predict_model


class _CallModel:
    def __init__(self):
        self.calls = []

    def eval(self):
        return None

    def __call__(
        self,
        u_0,
        *,
        koopman_steps,
        repeat_steps,
        sow,
    ):
        self.calls.append((koopman_steps, repeat_steps, sow))
        steps = koopman_steps * repeat_steps
        return jnp.broadcast_to(
            u_0[:, None],
            (u_0.shape[0], steps, *u_0.shape[1:]),
        )


class EvaluationRolloutTest(unittest.TestCase):
    def test_call_prediction_rounds_up_and_trims_partial_final_block(self):
        model = _CallModel()
        u_0 = jnp.ones((2, 8, 1), dtype=jnp.float32)
        target_shape = (2, 5, 8, 1)

        prediction = predict_model(
            model,
            u_0,
            t=jnp.arange(5),
            target_shape=target_shape,
            prediction_mode="call",
            koopman_steps=3,
        )

        self.assertEqual(model.calls, [(3, 2, False)])
        self.assertEqual(prediction.shape, target_shape)


if __name__ == "__main__":
    unittest.main()
