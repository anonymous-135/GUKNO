from __future__ import annotations

from flax import nnx
import jax.numpy as jnp
import numpy as np
import optax

from gukno.utils.train_eval_fns import get_train_eval


class _ScalarModel(nnx.Module):
    def __init__(self):
        self.value = nnx.Param(jnp.asarray(1.0))


def _scheduled_loss(model, batch, rng, update_step=None):
    del rng
    loss = (model.value[...] - batch) ** 2
    seen_step = jnp.asarray(update_step, dtype=loss.dtype)
    terms = {"u_loss": loss}
    metrics = {"total_loss": loss, "seen_update_step": seen_step}
    return loss, (terms, metrics)


_scheduled_loss.supports_update_step = True


def _weighted_loss(model, batch, weights):
    loss = weights["scale"] * (model.value[...] - batch) ** 2
    return loss, ({"weighted_loss": loss}, {"total_loss": loss})


_weighted_loss.requires_weights = True
_weighted_loss.requires_rng = False


def _metrics():
    return nnx.MultiMetric(
        total_loss=nnx.metrics.Average("total_loss"),
        seen_update_step=nnx.metrics.Average("seen_update_step"),
    )


def test_train_and_eval_steps_forward_dynamic_update_step():
    model = _ScalarModel()
    optimizer = nnx.Optimizer(
        model,
        optax.sgd(0.0),
        wrt=nnx.Param,
    )
    train_metrics = _metrics()
    eval_metrics = _metrics()
    grad_norm = nnx.metrics.Average("grad_norm")
    train_step, eval_step = get_train_eval(_scheduled_loss)

    train_step(
        model,
        optimizer,
        train_metrics,
        grad_norm,
        nnx.Rngs(0),
        batch=jnp.asarray(0.0),
        update_step=jnp.asarray(3, dtype=jnp.int32),
    )
    eval_step(
        model,
        eval_metrics,
        nnx.Rngs(1),
        batch=jnp.asarray(0.0),
        update_step=jnp.asarray(7, dtype=jnp.int32),
    )

    np.testing.assert_allclose(
        train_metrics.compute()["seen_update_step"],
        3.0,
    )
    np.testing.assert_allclose(
        eval_metrics.compute()["seen_update_step"],
        7.0,
    )


def test_train_step_forwards_explicit_weights_without_rng_loss_input():
    model = _ScalarModel()
    optimizer = nnx.Optimizer(model, optax.sgd(0.0), wrt=nnx.Param)
    metrics = nnx.MultiMetric(total_loss=nnx.metrics.Average("total_loss"))
    grad_norm = nnx.metrics.Average("grad_norm")
    train_step, _ = get_train_eval(_weighted_loss)

    train_step(
        model,
        optimizer,
        metrics,
        grad_norm,
        nnx.Rngs(0),
        batch=jnp.asarray(0.0),
        weights={"scale": jnp.asarray(2.0)},
    )

    np.testing.assert_allclose(metrics.compute()["total_loss"], 2.0)
