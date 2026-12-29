from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from flax import nnx
import jax.numpy as jnp
from ml_collections import ConfigDict
import numpy as np
import pytest

from gukno.loss_fns.loss_fns_gukno import loss_fn_gukno
from gukno.matrices.injective import InjectiveMatrix
from gukno.networks.autoencoders.glow import (
    Glow,
    GlowAutoencoder,
    TwoLayerInjectiveLift,
    UnconstrainedInjectiveLift,
    UnconstrainedMLPLift,
)


def _flow(channel_lift: str, **kwargs) -> Glow:
    return Glow(
        1,
        96,
        0,
        resolution=(8,),
        channel_lift=channel_lift,
        param_dtype=jnp.complex64,
        rngs=nnx.Rngs(params=0),
        **kwargs,
    )


def test_two_stage_injective_lift_uses_requested_midpoint_by_default():
    flow = _flow("injective_two_layer")
    lift = flow.lift_project

    assert isinstance(lift, TwoLayerInjectiveLift)
    assert lift.first.Q.d_out == 48
    assert lift.second.Q.d_in == 48
    assert lift.second.Q.d_out == 96

    value = (
        jnp.linspace(-1.0, 1.0, 16).reshape(2, 8, 1)
        * (1.0 + 0.25j)
    )
    np.testing.assert_allclose(
        lift.decode(lift.encode(value)),
        value,
        rtol=2e-4,
        atol=2e-4,
    )


def test_complex_injective_decode_remains_exact_for_nondiagonal_cholesky():
    """Regression for trainable NLS lifts after their first updates."""
    lift = InjectiveMatrix(
        3,
        5,
        rngs=nnx.Rngs(params=7),
        trainable=True,
        method="muon",
        param_dtype=jnp.complex64,
        dense_parameterization=True,
    )
    raw_factor = lift.R.L[...]
    raw_factor = raw_factor.at[1, 0].set(0.35 + 0.20j)
    raw_factor = raw_factor.at[2, 0].set(-0.15 + 0.10j)
    raw_factor = raw_factor.at[2, 1].set(0.25 - 0.30j)
    lift.R.L[...] = raw_factor
    value = (
        jnp.arange(24, dtype=jnp.float32).reshape(2, 4, 3) / 11.0
        + 1j * jnp.linspace(-0.5, 0.5, 24).reshape(2, 4, 3)
    )

    np.testing.assert_allclose(
        lift.decode(lift.encode(value)),
        value,
        rtol=2e-5,
        atol=2e-5,
    )


def test_direct_injective_and_free_linear_lifts_are_available():
    direct = _flow("injective")
    free = _flow("free_linear")

    assert direct.lift_project.Q.d_in == 1
    assert direct.lift_project.Q.d_out == 96
    assert isinstance(free.lift_project, UnconstrainedInjectiveLift)

    value = jnp.ones((2, 8, 1), dtype=jnp.complex64)
    np.testing.assert_allclose(
        free.reconstruct_lift(value),
        value,
        rtol=0.0,
        atol=1e-7,
    )


def test_free_mlp_uses_midpoint_and_has_independent_projector():
    flow = _flow("free_mlp")
    lift = flow.lift_project

    assert isinstance(lift, UnconstrainedMLPLift)
    assert lift.encoder_input.kernel.shape == (1, 48)
    assert lift.encoder_output.kernel.shape == (48, 96)
    assert lift.decoder_input.kernel.shape == (96, 48)
    assert lift.decoder_output.kernel.shape == (48, 1)

    value = jnp.ones((2, 8, 1), dtype=jnp.complex64)
    lifted = lift.encode(value)
    reconstruction = lift.decode(lifted)
    assert lifted.shape == (2, 8, 96)
    assert reconstruction.shape == value.shape
    assert bool(jnp.isfinite(flow.lift_reconstruction_loss(value)))


def test_lift_reconstruction_handles_realified_complex_inputs():
    model = GlowAutoencoder(
        spatial_dims=1,
        channels=1,
        latent_dim=4,
        complex_valued=True,
        convert_complex_to_real=True,
        complex_latent=False,
        encoder_args={"hidden_dim": 4, "modes": 2, "num_layers": 1},
        resolution=(8,),
        num_layers=0,
        channel_lift="free_linear",
        rngs=nnx.Rngs(params=0, dropout=1),
    )
    value = jnp.ones((2, 8, 1), dtype=jnp.complex64) * (1.0 + 2.0j)

    np.testing.assert_allclose(
        model.lift_reconstruction_loss(value),
        0.0,
        atol=1e-7,
    )


class _LiftBoundary:
    def __init__(self):
        self.calls = 0

    def lift_reconstruction_loss(self, value):
        self.calls += 1
        return jnp.mean(jnp.abs(value - (value + 0.25)) ** 2)


class _LossModel:
    spatial_dims = 1

    def __init__(self):
        self.autoencoder = _LiftBoundary()
        self.autoencode_calls = 0

    def encode(self, value):
        return value

    def rollout_with_latent(self, value, *, rollout_schedule, **kwargs):
        del kwargs
        horizon = sum(rollout_schedule)
        prediction = jnp.broadcast_to(
            value[:, None],
            (value.shape[0], horizon, *value.shape[1:]),
        )
        return prediction, prediction

    def autoencode(self, value):
        self.autoencode_calls += 1
        return value


def _loss_config(lift_weight: float) -> ConfigDict:
    return ConfigDict(
        {
            "dataloader": {"num_steps": 2},
            "loss_fn": {
                "error_metric": "mse",
                "backprop_steps": 2,
                "rollout_paths": "2",
                "rollout_sampling_policy": "fixed",
                "lift_reconstruction_weight": lift_weight,
            },
        }
    )


def test_lift_loss_does_not_enable_full_autoencoder_reconstruction():
    model = _LossModel()
    ema_model = _LossModel()
    loss = loss_fn_gukno(_loss_config(3.0))
    initial = jnp.ones((2, 8, 1), dtype=jnp.float32)
    trajectory = 2.0 * jnp.ones((2, 2, 8, 1), dtype=jnp.float32)
    weights = {
        "physical_prediction_loss_path_2": 2.0,
        "koopman_prediction_loss_path_2": 3.0,
    }

    total, (terms, metrics) = loss(
        model,
        (initial, trajectory),
        weights=weights,
        ema_model=ema_model,
    )
    prediction_loss = sum(
        weights[name] * terms[name]
        for name in weights
    )

    np.testing.assert_allclose(terms["lift_reconstruction_loss"], 0.25**2)
    np.testing.assert_allclose(total, prediction_loss + 3.0 * 0.25**2)
    assert "autoencoder_loss" not in terms
    assert metrics["lift_reconstruction_loss"] == terms["lift_reconstruction_loss"]
    assert model.autoencoder.calls == 1
    assert model.autoencode_calls == 0


def test_lift_reconstruction_weight_must_be_non_negative():
    with pytest.raises(ValueError, match="lift_reconstruction_weight"):
        loss_fn_gukno(_loss_config(-1.0))

