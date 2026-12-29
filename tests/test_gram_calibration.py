from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from pathlib import Path
import sys

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gukno.matrices.cholesky import CholeskyMatrix
from gukno.training.gram_calibration import (
    estimate_observable_gram,
    install_observable_gram,
    isotropically_loaded_gram,
    should_calibrate_gram,
)


@pytest.mark.parametrize("dense_parameterization", (False, True))
def test_fixed_cholesky_setter_preserves_complex_gram_orientation(
    dense_parameterization,
):
    lower = np.asarray(
        [
            [1.2, 0.0, 0.0],
            [0.3 + 0.2j, 0.9, 0.0],
            [-0.1 + 0.4j, 0.25 - 0.15j, 1.4],
        ],
        dtype=np.complex64,
    )
    gram = lower.conj() @ lower.T
    factor = CholeskyMatrix(
        3,
        param_dtype=jnp.complex64,
        dense_parameterization=dense_parameterization,
        trainable=False,
        rngs=nnx.Rngs(0),
    )

    factor.set_gram_matrix(gram)

    np.testing.assert_allclose(factor.matrix, lower, rtol=2e-6, atol=2e-6)
    np.testing.assert_allclose(
        factor.gram_matrix,
        gram,
        rtol=3e-6,
        atol=3e-6,
    )
    assert not jax.tree.leaves(nnx.state(factor, nnx.Param))
    assert jax.tree.leaves(nnx.state(factor))


def test_minimum_isotropic_loading_caps_condition_and_reports_raw_rank():
    # Rank-deficient empirical covariance: delta=(9-10*0)/(10-1)=1.
    empirical = np.diag([9.0, 1.0, 0.0])
    gram, diagnostics = isotropically_loaded_gram(
        empirical,
        condition_max=10.0,
    )
    eigenvalues = np.linalg.eigvalsh(gram)

    np.testing.assert_allclose(np.trace(gram), 3.0, rtol=1e-12)
    np.testing.assert_allclose(
        eigenvalues[-1] / eigenvalues[0],
        10.0,
        rtol=1e-12,
    )
    assert diagnostics["isotropic_loading"] == pytest.approx(1.0)
    assert diagnostics["numerical_rank"] == 2
    assert diagnostics["effective_rank"] < 2.0


def test_fixed_gram_is_part_of_model_state_and_round_trips():
    gram = np.asarray([[1.5, 0.2 - 0.1j], [0.2 + 0.1j, 0.8]])
    source = CholeskyMatrix(
        2,
        param_dtype=jnp.complex64,
        dense_parameterization=False,
        trainable=False,
        rngs=nnx.Rngs(0),
    )
    restored = CholeskyMatrix(
        2,
        param_dtype=jnp.complex64,
        dense_parameterization=False,
        trainable=False,
        rngs=nnx.Rngs(1),
    )
    source.set_gram_matrix(gram)

    nnx.update(restored, nnx.state(source))

    np.testing.assert_allclose(restored.gram_matrix, gram, rtol=2e-6, atol=2e-6)
    assert not jax.tree.leaves(nnx.state(restored, nnx.Param))


class _IdentityFunctionEncoder(nnx.Module):
    def __init__(self):
        self.spatial_axes = (-2,)

    def encode(self, states):
        return states


def test_estimator_uses_every_true_state_once_and_uncentered_complex_moment():
    initial = np.asarray(
        [
            [[1.0 + 1.0j, 2.0], [3.0 - 1.0j, 0.0]],
            [[0.0, 1.0j], [2.0, 3.0 - 1.0j]],
        ],
        dtype=np.complex64,
    )
    trajectory = np.asarray(
        [
            [[[2.0, 1.0], [0.0, 3.0j]]],
            [[[1.0 - 1.0j, 4.0], [3.0, 2.0 + 2.0j]]],
        ],
        dtype=np.complex64,
    )
    states = np.concatenate((initial[:, None], trajectory), axis=1)
    observables = states.mean(axis=-2).reshape(-1, states.shape[-1])
    expected = observables.conj().T @ observables / observables.shape[0]
    observable_sequence = states.mean(axis=-2)
    source = observable_sequence[:, :-1].reshape(-1, states.shape[-1])
    target = observable_sequence[:, 1:].reshape(-1, states.shape[-1])
    source_gram = source.conj().T @ source / source.shape[0]
    target_gram = target.conj().T @ target / target.shape[0]
    expected_lagged_drift = np.linalg.norm(target_gram - source_gram) / (
        0.5 * (np.linalg.norm(source_gram) + np.linalg.norm(target_gram))
    )

    result = estimate_observable_gram(
        _IdentityFunctionEncoder(),
        [(initial, trajectory)],
        condition_max=10.0,
        encode_batch_size=3,
    )

    assert result.num_trajectories == 2
    assert result.num_observations == 4
    assert result.num_batches == 1
    np.testing.assert_allclose(result.raw_gram, expected, rtol=1e-7, atol=1e-7)
    assert result.lagged_gram_relative_drift == pytest.approx(
        expected_lagged_drift,
        rel=1e-7,
    )
    assert np.linalg.cond(result.gram) <= 10.0 * (1.0 + 1e-8)


def test_calibration_schedule_starts_at_warmup_and_repeats_exactly():
    selected = [
        step
        for step in range(1, 30_001)
        if should_calibrate_gram(
            step,
            warmup_steps=10_000,
            every_steps=10_000,
        )
    ]
    assert selected == [10_000, 20_000, 30_000]


def test_installer_rejects_an_optimizer_trainable_factor():
    class _Koopman(nnx.Module):
        def __init__(self):
            self.R = CholeskyMatrix(2, trainable=True, rngs=nnx.Rngs(0))

    class _Model(nnx.Module):
        def __init__(self):
            self.koopman = _Koopman()

    with pytest.raises(ValueError, match="gram_trainable=false"):
        install_observable_gram(_Model(), np.eye(2))
