from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from flax import nnx
import pytest

from gukno.networks.autoencoders.glow import GlowAutoencoder
from gukno.networks.autoencoders.fno_autoencoder import (
    FNOAutoencoder,
)
from gukno.networks.gukno import GUKNO
from gukno.networks.latent_evolution_networks import (
    FunctionLatentEvolutionNetwork,
)


def _fno_args():
    return {
        "hidden_dim": 4,
        "modes": 2,
        "num_layers": 1,
        "norm": None,
    }


def _gukno():
    return GUKNO(
        autoencoder_type="fno",
        koopman_dim=4,
        spatial_dims=1,
        channels=1,
        rank=1.0,
        gram_matrix=False,
        eigval_network=False,
        encoder_args=_fno_args(),
        decoder_args=_fno_args(),
        autoencoder_args={
            "positional_encoding_args": {"num_frequencies": 1},
            "functional_args": {"num_frequencies": 1},
        },
        rngs=nnx.Rngs(params=0, dropout=1),
    )


def test_fno_autoencoder_option():
    model = _gukno()

    assert isinstance(model.autoencoder, FNOAutoencoder)
    assert isinstance(
        model.latent_evolution_network,
        FunctionLatentEvolutionNetwork,
    )
    assert model.latent_state is model.latent_evolution_network
    assert model.autoencoder_type == "fno"


def test_gukno_rejects_unknown_autoencoders():
    with pytest.raises(ValueError, match="autoencoder_type must be one of"):
        GUKNO(autoencoder_type="iresfno", rngs=nnx.Rngs(params=0, dropout=1))


def test_gukno_uses_the_glow_autoencoder_by_default():
    model = GUKNO(
        koopman_dim=4,
        spatial_dims=1,
        channels=1,
        rank=1.0,
        gram_matrix=False,
        eigval_network=False,
        encoder_args=_fno_args(),
        autoencoder_args={
            "num_layers": 1,
            "channel_lift": "zero_pad",
            "channel_mixing": "lu",
            "coupling_type": "additive",
            "resolution": (8,),
        },
        rngs=nnx.Rngs(params=0, dropout=1),
    )

    assert isinstance(model.autoencoder, GlowAutoencoder)
    assert isinstance(
        model.latent_evolution_network,
        FunctionLatentEvolutionNetwork,
    )
    assert model.autoencoder_type == "glow"
