from __future__ import annotations

import os
from pathlib import Path
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flax import nnx
import jax.numpy as jnp
from ml_collections import ConfigDict
import numpy as np

from configs.gukno import get_config as get_gukno_config
from gukno.loss_fns.loss_fns_gukno import loss_fn_gukno
from gukno.matrices.lu import LUDecomposition
from gukno.networks.autoencoders.glow import GlowAutoencoder


def _small_glow() -> GlowAutoencoder:
    return GlowAutoencoder(
        spatial_dims=1,
        channels=1,
        latent_dim=4,
        complex_valued=False,
        complex_latent=False,
        encoder_args={
            "hidden_dim": 4,
            "modes": 4,
            "num_layers": 1,
            "norm": None,
        },
        decoder_args={
            "hidden_dim": 4,
            "modes": 4,
            "num_layers": 1,
            "norm": None,
        },
        resolution=(8,),
        num_layers=1,
        coupling_type="additive",
        channel_mixing="lu_learnable",
        rngs=nnx.Rngs(params=0, dropout=1),
    )


def test_learnable_lu_mixer_is_available_without_changing_the_default():
    base = get_gukno_config()

    assert base.arch.autoencoder_args.channel_mixing == "unitary_learnable"

    model = _small_glow()
    assert isinstance(model.flow.blocks[0].channel_mixing, LUDecomposition)
    assert model.flow.blocks[0].channel_mixing.trainable


def test_decoder_is_the_exact_inverse():
    model = _small_glow()
    u = jnp.linspace(-1.0, 1.0, 16, dtype=jnp.float32).reshape(2, 8, 1)

    np.testing.assert_allclose(
        model.decode(model.encode(u)),
        u,
        rtol=2e-4,
        atol=2e-4,
    )


class _LossModel:
    spatial_dims = 1

    def __init__(self):
        self.autoencode_calls = 0

    def encode(self, u):
        return u

    def rollout_with_latent(self, u_0, *, rollout_schedule, **kwargs):
        del kwargs
        horizon = sum(rollout_schedule)
        prediction = jnp.broadcast_to(
            u_0[:, None],
            (u_0.shape[0], horizon, *u_0.shape[1:]),
        )
        return prediction, prediction

    def autoencode(self, u):
        self.autoencode_calls += 1
        return u + 0.5


def test_reconstruction_option_adds_the_autoencoder_loss():
    config = ConfigDict({
        "dataloader": {"num_steps": 2},
        "loss_fn": {
            "error_metric": "mse",
            "backprop_steps": 2,
            "rollout_paths": "2",
            "include_reconstruction": True,
        },
    })
    model = _LossModel()
    u_0 = jnp.ones((2, 8, 1), dtype=jnp.float32)
    u_traj = jnp.full((2, 2, 8, 1), 2.0, dtype=jnp.float32)
    loss_fn = loss_fn_gukno(config)

    _, (terms, _) = loss_fn(
        model,
        (u_0, u_traj),
        weights={
            "physical_prediction_loss_path_2": 1.0,
            "koopman_prediction_loss_path_2": 1.0,
            "autoencoder_loss": 1.0,
        },
        ema_model=_LossModel(),
    )

    assert loss_fn.required_weight_names[-1] == "autoencoder_loss"
    np.testing.assert_allclose(terms["autoencoder_loss"], 0.25)
    assert model.autoencode_calls == 1
