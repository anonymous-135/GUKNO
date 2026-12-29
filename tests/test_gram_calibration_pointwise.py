from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from pathlib import Path
import sys

from flax import nnx
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gukno.training.gram_calibration import (
    estimate_observable_gram,
    fit_neural_stationary_weights,
)


class _ChannelsLastEncoder(nnx.Module):
    """Treats the state itself as the encoded field, shape (batch, x, channel)."""

    def __init__(self):
        self.spatial_axes = (-2,)

    def encode(self, states):
        return states


def _corpus(num_trajectories=6, length=5, points=7, channels=3, seed=0):
    rng = np.random.default_rng(seed)
    states = rng.normal(size=(num_trajectories, length, points, channels))
    states = states + 1j * rng.normal(size=states.shape)
    states = states.astype(np.complex64)
    return [(states[:, 0], states[:, 1:])], states


def test_pointwise_gram_averages_outer_products_before_the_state_average():
    corpus, states = _corpus()
    flat = states.reshape(-1, states.shape[2], states.shape[3])
    expected = np.einsum("bnc,bnd->cd", flat.conj(), flat) / (
        flat.shape[0] * flat.shape[1]
    )
    mean_of_states = flat.mean(axis=1)
    second_moment_of_mean = (
        mean_of_states.conj().T @ mean_of_states / flat.shape[0]
    )

    result = estimate_observable_gram(
        _ChannelsLastEncoder(),
        corpus,
        condition_max=1e6,
        pooling="pointwise",
    )

    np.testing.assert_allclose(result.raw_gram, expected, rtol=1e-5, atol=1e-6)
    assert not np.allclose(expected, second_moment_of_mean, atol=1e-2)
    assert result.pooling == "pointwise"
    assert result.num_observations == flat.shape[0]


def test_pointwise_invariance_metrics_vanish_for_a_stationary_corpus():
    # Every state of a trajectory is the same field, so the second moment is
    # identical at all times and under any lag.
    rng = np.random.default_rng(1)
    base = rng.normal(size=(8, 1, 6, 3)).astype(np.float32)
    states = np.repeat(base, 5, axis=1)
    corpus = [(states[:, 0], states[:, 1:])]

    result = estimate_observable_gram(
        _ChannelsLastEncoder(),
        corpus,
        condition_max=1e6,
        pooling="pointwise",
    )
    metrics = result.metrics()

    for lag in (1, 2, 4, 8):
        key = f"lag{lag}_gram_drift_uniform"
        if lag < 5:
            assert metrics[key] == pytest.approx(0.0, abs=1e-6)
    assert metrics["time_halves_gram_drift_uniform"] == pytest.approx(
        0.0, abs=1e-6
    )
    assert result.lagged_gram_relative_drift == pytest.approx(0.0, abs=1e-6)


def test_pointwise_invariance_metrics_detect_a_growing_corpus():
    rng = np.random.default_rng(2)
    base = rng.normal(size=(8, 1, 6, 3)).astype(np.float32)
    scale = (1.0 + np.arange(5, dtype=np.float32))[None, :, None, None]
    states = base * scale
    corpus = [(states[:, 0], states[:, 1:])]

    metrics = estimate_observable_gram(
        _ChannelsLastEncoder(),
        corpus,
        condition_max=1e6,
        pooling="pointwise",
    ).metrics()

    assert metrics["time_halves_gram_drift_uniform"] > 0.3
    assert metrics["lag1_gram_drift_uniform"] > 0.1


def test_weighted_pointwise_estimate_reports_heldout_stationarity():
    corpus, _ = _corpus(num_trajectories=12, length=9, seed=3)

    result = estimate_observable_gram(
        _ChannelsLastEncoder(),
        corpus,
        condition_max=10.0,
        pooling="pointwise",
        weighting="neural_stationary",
        stationarity_lags=(1, 2),
        measure_num_steps=20,
        measure_batch_size=64,
        holdout_fraction=0.25,
    )
    metrics = result.metrics()

    assert np.isfinite(result.gram).all()
    assert np.linalg.cond(result.gram) <= 10.0 * (1.0 + 1e-8)
    for key in (
        "heldout_stationarity_unweighted",
        "heldout_stationarity_weighted",
        "heldout_stationarity_ratio",
        "lag1_gram_drift_weighted",
        "time_halves_gram_drift_weighted",
        "weighted_vs_uniform_gram_difference",
    ):
        assert np.isfinite(metrics[key]), key
    assert 0.0 < result.measure_effective_sample_fraction <= 1.0


def test_weight_fit_leaves_heldout_trajectories_out_of_the_loss():
    rng = np.random.default_rng(4)
    sequences = rng.normal(size=(10, 6, 3)).astype(np.float32)

    weights, diagnostics = fit_neural_stationary_weights(
        sequences,
        lags=(1,),
        num_steps=5,
        batch_size=32,
        holdout_fraction=0.2,
    )

    assert weights.shape == (60,)
    assert weights.sum() == pytest.approx(1.0)
    assert (weights > 0).all()
    assert "heldout_stationarity_ratio" in diagnostics


def test_unknown_pooling_is_rejected():
    corpus, _ = _corpus()
    with pytest.raises(ValueError, match="pooling"):
        estimate_observable_gram(
            _ChannelsLastEncoder(),
            corpus,
            condition_max=10.0,
            pooling="spatial",
        )


def test_rank_deficient_gram_from_zero_padded_channels_is_accepted():
    # Zero-padded latent channels make the Gram exactly rank deficient; float32
    # rounding must not turn that into a rejected, "not positive" matrix.
    rng = np.random.default_rng(5)
    states = rng.normal(size=(6, 4, 9, 6)).astype(np.float32)
    states[..., 3:] = 0.0
    corpus = [(states[:, 0], states[:, 1:])]

    result = estimate_observable_gram(
        _ChannelsLastEncoder(),
        corpus,
        condition_max=10.0,
        pooling="pointwise",
    )

    assert np.isfinite(result.gram).all()
    assert np.linalg.cond(result.gram) <= 10.0 * (1.0 + 1e-8)
    assert result.numerical_rank <= 3


def test_whitened_drift_counts_every_direction_equally():
    from gukno.training.gram_calibration import _whitened_drift

    source = np.diag([100.0, 1.0, 0.1])
    # A 10% change in the smallest direction only: invisible to a plain
    # Frobenius comparison, but a 10% change per direction after whitening.
    target = np.diag([100.0, 1.0, 0.11])

    drift, count = _whitened_drift(source, target)

    assert count == 3
    assert drift == pytest.approx(0.1 / np.sqrt(3), rel=1e-6)
    assert _whitened_drift(source, source)[0] == pytest.approx(0.0, abs=1e-12)
