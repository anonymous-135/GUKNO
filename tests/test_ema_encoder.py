from __future__ import annotations

import unittest

import jax.numpy as jnp
import optax
from flax import nnx
from jax.lax import stop_gradient

from gukno.networks.gukno import GUKNO
from gukno.training.loop import update_ema_model
from gukno.utils.train_eval_fns import get_train_eval


class _Encoder(nnx.Module):
    def __init__(self, value: float):
        self.weight = nnx.Param(jnp.asarray(value, dtype=jnp.float32))

    def __call__(self, x):
        return self.weight[...] * x


class _Model(nnx.Module):
    def __init__(self, value: float):
        self.encoder = _Encoder(value)

    def __call__(self, x):
        return self.encoder(x)


class _EncoderView(nnx.Module):
    def __init__(self, encoder: _Encoder):
        self.encoder = encoder

    def __call__(self, x):
        return self.encoder(x)


class _Autoencoder(nnx.Module):
    def __init__(self, value: float):
        self._encoder = _Encoder(value)

    @property
    def encoder(self):
        return _EncoderView(self._encoder)

    def encode(self, x):
        return self._encoder(x)


class _AutoencoderModel(nnx.Module):
    def __init__(self, value: float):
        self.autoencoder = _Autoencoder(value)

    def __call__(self, x):
        return self.autoencoder.encode(x)


def _loss_fn(model, batch, rng=nnx.Rngs(0), ema_model=None):
    del rng
    prediction = model(batch)
    if ema_model is None:
        target = jnp.asarray(0.0, dtype=prediction.dtype)
    else:
        target = ema_model(batch)
    loss = (prediction - stop_gradient(target)) ** 2
    return loss, (None, {"loss": loss})


def _gukno_encoder_loss(model, batch, rng=nnx.Rngs(0), ema_model=None):
    del rng
    prediction = model.encode(batch)
    target = ema_model.encode(batch)
    loss = jnp.mean(jnp.abs(prediction - target) ** 2)
    return loss, (None, {"loss": loss})


class EMAEncoderTest(unittest.TestCase):
    def assert_ema_update(
        self,
        model,
        ema_source,
        get_weight,
        *,
        ema_decay,
    ):
        optimizer = nnx.Optimizer(model, optax.sgd(0.1), wrt=nnx.Param)
        metrics = nnx.MultiMetric(loss=nnx.metrics.Average("loss"))
        grad_norm = nnx.metrics.Average("grad_norm")
        ema = nnx.EMA(ema_source, decay=ema_decay, only=nnx.Param)
        ema_model = ema.apply_to(nnx.clone(model))
        ema_model.eval()
        train_step, _ = get_train_eval(
            _loss_fn,
            use_ema_encoder=True,
        )

        old_target = get_weight(ema_model)
        train_step(
            model,
            optimizer,
            metrics,
            grad_norm,
            nnx.Rngs(0),
            ema,
            ema_model,
            batch=jnp.asarray(1.0, dtype=jnp.float32),
        )

        expected_online = jnp.asarray(3.6, dtype=jnp.float32)
        expected_target = ema_decay * old_target + (1.0 - ema_decay) * expected_online

        self.assertAlmostEqual(float(get_weight(model)), float(expected_online), delta=1e-6)
        self.assertAlmostEqual(
            float(get_weight(ema_model)),
            float(expected_target),
            delta=1e-6,
        )

    def test_target_encoder_updates_by_ema_after_online_optimizer_step(self):
        self.assert_ema_update(
            _Model(2.0),
            _Model(10.0),
            lambda model: model.encoder.weight[...],
            ema_decay=0.5,
        )

    def test_autoencoder_target_encoder_property_updates_by_ema(self):
        self.assert_ema_update(
            _AutoencoderModel(2.0),
            _AutoencoderModel(10.0),
            lambda model: model.autoencoder._encoder.weight[...],
            ema_decay=0.5,
        )

    def test_gradient_accumulation_updates_ema_once_per_optimizer_update(self):
        model = _Model(2.0)
        optimizer = nnx.Optimizer(
            model,
            optax.MultiSteps(optax.sgd(0.1), every_k_schedule=2),
            wrt=nnx.Param,
        )
        metrics = nnx.MultiMetric(loss=nnx.metrics.Average("loss"))
        grad_norm = nnx.metrics.Average("grad_norm")
        ema = nnx.EMA(_Model(10.0), decay=0.5, only=nnx.Param)
        ema_model = ema.apply_to(nnx.clone(model))
        ema_model.eval()
        train_step, _ = get_train_eval(
            _loss_fn,
            use_ema_encoder=True,
            update_ema_every_step=False,
        )

        for _ in range(2):
            train_step(
                model,
                optimizer,
                metrics,
                grad_norm,
                nnx.Rngs(0),
                ema,
                ema_model,
                batch=jnp.asarray(1.0, dtype=jnp.float32),
            )
        update_ema_model(ema, model)

        expected_online = jnp.asarray(3.6, dtype=jnp.float32)
        expected_target = 0.5 * jnp.asarray(10.0) + 0.5 * expected_online
        self.assertAlmostEqual(
            float(model.encoder.weight[...]),
            float(expected_online),
            delta=1e-6,
        )
        self.assertAlmostEqual(
            float(ema_model.encoder.weight[...]),
            float(expected_target),
            delta=1e-6,
        )

    def test_uses_flax_nnx_ema(self):
        model = _Model(2.0)
        ema = nnx.EMA(model, decay=0.999, only=nnx.Param)

        self.assertIsInstance(ema, nnx.EMA)
        self.assertAlmostEqual(float(ema.decay), 0.999)

    def test_full_gukno_ema_target_does_not_alias_online_rng_state(self):
        model = GUKNO(
            koopman_dim=4,
            spatial_dims=1,
            channels=1,
            rank=1.0,
            koopman_matrix="unitary_factorized",
            complex_valued=False,
            autoencoder_type="fno",
            encoder_args={
                "hidden_dim": 4,
                "modes": 2,
                "num_layers": 2,
                "norm": None,
            },
            decoder_args={
                "hidden_dim": 4,
                "modes": 2,
                "num_layers": 2,
                "norm": None,
            },
            autoencoder_args={
                "positional_encoding_args": {"num_frequencies": 1},
                "functional_args": {"num_frequencies": 1},
            },
            eigval_network=False,
            gram_matrix=False,
            rngs=nnx.Rngs(params=0, dropout=1),
        )
        optimizer = nnx.Optimizer(model, optax.sgd(0.1), wrt=nnx.Param)
        metrics = nnx.MultiMetric(loss=nnx.metrics.Average("loss"))
        grad_norm = nnx.metrics.Average("grad_norm")
        ema = nnx.EMA(model, decay=0.999, only=nnx.Param)
        ema_model = ema.apply_to(nnx.clone(model))
        ema_model.eval()
        train_step, _ = get_train_eval(
            _gukno_encoder_loss,
            use_ema_encoder=True,
        )

        train_step(
            model,
            optimizer,
            metrics,
            grad_norm,
            nnx.Rngs(2),
            ema,
            ema_model,
            batch=jnp.ones((2, 8, 1), dtype=jnp.float32),
        )

        self.assertTrue(jnp.isfinite(metrics.compute()["loss"]))


if __name__ == "__main__":
    unittest.main()
