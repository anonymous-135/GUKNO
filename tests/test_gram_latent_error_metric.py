from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax.numpy as jnp
from ml_collections import ConfigDict
import numpy as np
import pytest

from gukno.loss_fns.loss_fns_gukno import loss_fn_gukno


class _Factor:
    def __init__(self, matrix):
        self.matrix = jnp.asarray(matrix)


class _Koopman:
    def __init__(self, matrix):
        self.R = _Factor(matrix)


class _Model:
    """Predicts the initial state for every step; latents equal the state."""

    spatial_dims = 1

    def __init__(self, matrix):
        self.koopman = _Koopman(matrix)

    def encode(self, value):
        return value

    def rollout_with_latent(self, value, *, rollout_schedule, **kwargs):
        horizon = sum(rollout_schedule)
        prediction = jnp.broadcast_to(value[:, None], (value.shape[0], horizon, *value.shape[1:]))
        return prediction, prediction


def _loss(metric):
    return loss_fn_gukno(ConfigDict({
        "dataloader": {"num_steps": 2},
        "loss_fn": {"error_metric": "mse", "backprop_steps": 2, "rollout_paths": "2",
                    "rollout_sampling_policy": "fixed", "latent_error_metric": metric},
    }))


def _terms(metric, factor):
    rng = np.random.default_rng(0)
    initial = jnp.asarray(rng.normal(size=(2, 8, 3)), dtype=jnp.float32)
    trajectory = jnp.asarray(rng.normal(size=(2, 2, 8, 3)), dtype=jnp.float32)
    weights = {"physical_prediction_loss_path_2": 1.0, "koopman_prediction_loss_path_2": 1.0}
    _, (terms, _) = _loss(metric)(_Model(factor), (initial, trajectory), weights=weights,
                                   ema_model=_Model(factor))
    error = np.asarray(initial)[:, None] - np.asarray(trajectory)
    return terms, error


def test_gram_metric_equals_euclidean_for_identity_metric():
    eye = np.eye(3, dtype=np.float32)
    gram, _ = _terms("gram", eye)
    euclidean, _ = _terms("euclidean", eye)
    np.testing.assert_allclose(gram["koopman_prediction_loss_path_2"],
                               euclidean["koopman_prediction_loss_path_2"], rtol=1e-6)


def test_gram_metric_weights_latent_errors_by_the_factor():
    factor = np.diag([1.0, 10.0, 0.1]).astype(np.float32)
    terms, error = _terms("gram", factor)
    expected = np.mean(np.abs(error @ factor) ** 2)
    np.testing.assert_allclose(terms["koopman_prediction_loss_path_2"], expected, rtol=1e-5)
    # The physical term is unchanged.
    np.testing.assert_allclose(terms["physical_prediction_loss_path_2"], np.mean(error ** 2), rtol=1e-5)


def test_unknown_latent_metric_is_rejected():
    with pytest.raises(ValueError, match="latent_error_metric"):
        _loss("mahalanobis")
