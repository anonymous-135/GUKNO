from __future__ import annotations

from pathlib import Path
import sys

import jax.numpy as jnp
from flax import nnx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.gukno import get_config as get_gukno_config
from examples.utils.evaluation import evaluate_gukno_boundary_metrics
from examples.utils.training import _training_boundary_block_steps
from gukno.networks.gukno import GUKNO


class _InstrumentedModel:
    dt = 0.25

    def eval(self):
        return None

    def rollout_boundary_metrics(
        self,
        u0,
        *,
        koopman_steps,
        repeat_steps,
        dt,
    ):
        assert dt == self.dt
        shape = (u0.shape[0], repeat_steps - 1)
        values = jnp.full(shape, float(koopman_steps))
        return {"latent_closure_relative_l2": values}


def test_boundary_summary_aggregates_each_physical_interval_separately():
    u0 = jnp.ones((2, 8, 1))
    target = jnp.ones((2, 4, 8, 1))

    metrics = evaluate_gukno_boundary_metrics(
        _InstrumentedModel(),
        [(u0, target)],
        block_steps=2,
    )

    assert metrics == {
        "block_latent/latent_closure_relative_l2/mean": 2.0,
        "block_latent/latent_closure_relative_l2/max": 2.0,
        "one_latent/latent_closure_relative_l2/mean": 1.0,
        "one_latent/latent_closure_relative_l2/max": 1.0,
    }


def test_boundary_summary_accepts_all_active_training_intervals():
    u0 = jnp.ones((2, 8, 1))
    target = jnp.ones((2, 8, 8, 1))

    metrics = evaluate_gukno_boundary_metrics(
        _InstrumentedModel(),
        [(u0, target)],
        block_steps=(1, 4, 8),
    )

    assert set(metrics) == {
        f"physical_{step}/latent_closure_relative_l2/{summary}"
        for step in (1, 4)
        for summary in ("mean", "max")
    }
    assert metrics["physical_1/latent_closure_relative_l2/mean"] == 1.0
    assert metrics["physical_4/latent_closure_relative_l2/max"] == 4.0


def test_base_config_instruments_one_four_and_eight_step_intervals():
    config = get_gukno_config()

    assert _training_boundary_block_steps(config.loss_fn) == (1, 4, 8)


def test_boundary_instrumentation_is_gated_off_in_the_shared_config():
    config = get_gukno_config()

    assert config.evaluation.boundary_instrumentation is False
    assert config.evaluation.boundary_instrumentation_max_batches == -1


def test_boundary_metrics_of_a_glow_model():
    model = GUKNO(
        koopman_dim=4,
        spatial_dims=1,
        channels=1,
        rank=1.0,
        koopman_matrix="unitary_factorized",
        complex_valued=False,
        gram_matrix=False,
        eigval_network=True,
        eigval_refresh_mode="trajectory",
        stiefel_method="muon",
        dt=0.1,
        rollout_type="physical",
        encoder_args={
            "hidden_dim": 4,
            "modes": 2,
            "num_layers": 1,
            "norm": None,
        },
        decoder_args={
            "hidden_dim": 4,
            "modes": 2,
            "num_layers": 1,
            "norm": None,
        },
        autoencoder_args={
            "num_layers": 1,
            "channel_lift": "zero_pad",
            "channel_mixing": "lu_learnable",
            "coupling_type": "additive",
            "resolution": (8,),
        },
        rngs=nnx.Rngs(params=0, dropout=1),
    )
    model.eval()
    metrics = model.rollout_boundary_metrics(
        jnp.ones((2, 8, 1)),
        koopman_steps=1,
        repeat_steps=3,
    )

    assert all(values.shape == (2, 2) for values in metrics.values())
    assert all(bool(jnp.all(jnp.isfinite(values))) for values in metrics.values())
