from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
from ml_collections import ConfigDict

from gukno.loss_fns.loss_fns_gukno import (
    _empirical_observable_gram,
    _inactive_drift_regularization,
    loss_fn_gukno,
)
from gukno.matrices.cholesky import CholeskyMatrix
from gukno.matrices.orthogonal_decomposition import OrthogonalDecompositionMatrix
from gukno.matrices.unitary_decomposition import UnitaryDecompositionMatrix


def _raw_cholesky_parameter(matrix: jax.Array, eps: float) -> jax.Array:
    """Convert a desired lower factor to the module's raw parameterization."""
    diagonal_indices = jnp.diag_indices(matrix.shape[0])
    diagonal = jnp.diag(matrix).real - eps
    raw = matrix.at[diagonal_indices].set(
        jnp.log(jnp.expm1(diagonal)).astype(matrix.dtype)
    )
    return raw


def _set_cholesky_factor(factor: CholeskyMatrix, matrix: jax.Array) -> None:
    assert factor.dense_parameterization
    factor.L[...] = _raw_cholesky_parameter(matrix, factor.eps)


def _complex_lower_factor(dim: int) -> jax.Array:
    assert dim >= 4
    factor = jnp.eye(dim, dtype=jnp.complex64)
    factor = factor.at[jnp.diag_indices(dim)].set(
        jnp.linspace(0.75, 1.45, dim, dtype=jnp.float32)
    )
    factor = factor.at[1, 0].set(0.30 + 0.20j)
    factor = factor.at[2, 0].set(-0.15 + 0.35j)
    factor = factor.at[2, 1].set(0.25 - 0.10j)
    factor = factor.at[3, 0].set(0.10 - 0.25j)
    factor = factor.at[3, 2].set(-0.20 - 0.15j)
    return factor


def _unitary(
    *,
    dim: int = 4,
    rank: int = 2,
    eigval_network: bool = False,
    eigval_context_mode: str = "full",
    aggregation_fn=nnx.identity,
) -> UnitaryDecompositionMatrix:
    module = UnitaryDecompositionMatrix(
        dim,
        rank,
        spatial_dims=1,
        eigval_network=eigval_network,
        eigval_context_mode=eigval_context_mode,
        gram_matrix=True,
        gram_identity_init=True,
        gram_dense_parameterization=True,
        param_dtype=jnp.complex64,
        complex_input=True,
        dropout=0.0,
        method="cayley",
        aggregation_fn=aggregation_fn,
        rngs=nnx.Rngs(params=7, dropout=8),
    )
    _set_cholesky_factor(module.R, _complex_lower_factor(dim))
    return module


def _row_projector(module: UnitaryDecompositionMatrix) -> jax.Array:
    q = module.S.Q.matrix
    identity = jnp.eye(module.dim, dtype=q.dtype)
    return identity - q.conj() @ q.T


def test_cholesky_gram_matrix_has_the_mathematical_orientation_and_is_hermitian():
    factor = CholeskyMatrix(
        4,
        param_dtype=jnp.complex64,
        identity_init=True,
        dense_parameterization=True,
        rngs=nnx.Rngs(0),
    )
    lower = _complex_lower_factor(4)
    _set_cholesky_factor(factor, lower)

    expected = lower.conj() @ lower.T
    wrong_orientation = lower.conj().T @ lower

    np.testing.assert_allclose(factor.matrix, lower, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        factor.gram_matrix,
        expected,
        rtol=1e-6,
        atol=1e-6,
    )
    assert not np.allclose(factor.gram_matrix, wrong_orientation)
    np.testing.assert_allclose(
        factor.gram_matrix,
        factor.gram_matrix.conj().T,
        rtol=1e-6,
        atol=1e-6,
    )
    assert float(jnp.min(jnp.linalg.eigvalsh(factor.gram_matrix))) > 0.0


def test_complex_inactive_coordinates_match_explicit_row_projector():
    module = _unitary()
    key_real, key_imag = jax.random.split(jax.random.key(10))
    x = (
        jax.random.normal(key_real, (3, 5, module.dim))
        + 1j * jax.random.normal(key_imag, (3, 5, module.dim))
    )

    whitened = module.R.encode(x)
    expected = whitened @ _row_projector(module)

    np.testing.assert_allclose(
        module.inactive_coordinates(x),
        expected,
        rtol=2e-5,
        atol=2e-5,
    )


def test_complex_inactive_coordinates_are_preserved_by_latent_evolution():
    module = _unitary()
    key_real, key_imag = jax.random.split(jax.random.key(11))
    x = (
        jax.random.normal(key_real, (3, 5, module.dim))
        + 1j * jax.random.normal(key_imag, (3, 5, module.dim))
    )
    spectral_context = jnp.asarray(
        [[0.7, -1.1], [1.3, 0.4], [-0.8, 1.7]],
        dtype=jnp.float32,
    )
    evolved = module(
        x,
        t=jnp.asarray([0.2, 0.9], dtype=jnp.float32),
        spectral_context=spectral_context,
    )
    initial_inactive = module.inactive_coordinates(x)

    for time_index in range(evolved.shape[1]):
        np.testing.assert_allclose(
            module.inactive_coordinates(evolved[:, time_index]),
            initial_inactive,
            rtol=4e-5,
            atol=4e-5,
        )
    assert float(jnp.max(jnp.abs(evolved[:, 0] - x))) > 1e-3


def test_eigenvalue_context_modes_match_their_declared_features():
    aggregate = lambda value: jnp.mean(value, axis=-2)
    key_real, key_imag = jax.random.split(jax.random.key(12))
    x = (
        jax.random.normal(key_real, (3, 6, 4))
        + 1j * jax.random.normal(key_imag, (3, 6, 4))
    )

    for mode in ("full", "inactive", "invariants"):
        module = _unitary(
            eigval_network=True,
            eigval_context_mode=mode,
            aggregation_fn=aggregate,
        )
        if mode == "full":
            features = aggregate(x)
        elif mode == "inactive":
            features = module.inactive_coordinates(aggregate(x))
        else:
            whitened = module.R.encode(x)
            modal = module.S.Q.decode(whitened)
            actions = aggregate(jnp.abs(modal) ** 2)
            features = (
                module.inactive_coordinates(aggregate(x))
                + module.S.Q.encode(actions.astype(whitened.dtype))
            )
            np.testing.assert_allclose(
                module.invariant_context(x),
                features,
                rtol=3e-5,
                atol=3e-5,
            )

        np.testing.assert_allclose(
            module.spectral_context(x),
            module.S.eigvals(features),
            rtol=2e-5,
            atol=2e-5,
        )


def test_structural_invariant_context_is_preserved_by_latent_evolution():
    aggregate = lambda value: jnp.mean(value, axis=-2)
    module = _unitary(
        eigval_network=True,
        eigval_context_mode="invariants",
        aggregation_fn=aggregate,
    )
    key_real, key_imag = jax.random.split(jax.random.key(13))
    x = (
        jax.random.normal(key_real, (2, 7, module.dim))
        + 1j * jax.random.normal(key_imag, (2, 7, module.dim))
    )
    context = module.spectral_context(x)
    evolved = module(
        x,
        t=jnp.asarray([0.15, 0.65], dtype=jnp.float32),
        spectral_context=context,
    )
    expected_inactive = module.inactive_context(x)
    expected_invariants = module.invariant_context(x)

    for time_index in range(evolved.shape[1]):
        state = evolved[:, time_index]
        np.testing.assert_allclose(
            module.inactive_context(state),
            expected_inactive,
            rtol=5e-5,
            atol=5e-5,
        )
        np.testing.assert_allclose(
            module.invariant_context(state),
            expected_invariants,
            rtol=5e-5,
            atol=5e-5,
        )
        np.testing.assert_allclose(
            module.spectral_context(state),
            context,
            rtol=6e-5,
            atol=6e-5,
        )


def test_real_rotation_block_actions_are_preserved_by_latent_evolution():
    aggregate = lambda value: jnp.mean(value, axis=-2)
    module = OrthogonalDecompositionMatrix(
        6,
        4,
        eigval_network=True,
        eigval_context_mode="invariants",
        gram_matrix=True,
        gram_identity_init=True,
        gram_dense_parameterization=True,
        dropout=0.0,
        method="cayley",
        aggregation_fn=aggregate,
        rngs=nnx.Rngs(params=15, dropout=16),
    )
    x = jax.random.normal(jax.random.key(17), (3, 7, 6))
    context = module.spectral_context(x)
    evolved = module(
        x,
        t=jnp.asarray([0.25, 0.8], dtype=jnp.float32),
        spectral_context=context,
    )
    expected_actions = module.active_actions(x)
    expected_context = module.invariant_context(x)

    assert expected_actions.shape == (3, 2)
    assert expected_context.shape == (3, 6)
    for time_index in range(evolved.shape[1]):
        state = evolved[:, time_index]
        np.testing.assert_allclose(
            module.active_actions(state),
            expected_actions,
            rtol=4e-5,
            atol=4e-5,
        )
        np.testing.assert_allclose(
            module.invariant_context(state),
            expected_context,
            rtol=5e-5,
            atol=5e-5,
        )


def test_empirical_mean_gram_uses_complex_covariance_orientation_and_is_psd():
    latent = jnp.asarray(
        [
            [
                [[1 + 2j, 2 - 1j], [3 - 1j, -1 + 0.5j]],
                [[-2 + 1j, 0.5 + 2j], [1 + 0j, 3 - 2j]],
            ],
            [
                [[0.5 - 1j, 2 + 3j], [-1 + 2j, 4 + 0j]],
                [[2 + 0.5j, -2 + 1j], [1 - 3j, 0.5 - 0.5j]],
            ],
        ],
        dtype=jnp.complex64,
    )
    observables = latent.mean(axis=-2).reshape(-1, latent.shape[-1])
    expected = observables.conj().T @ observables / observables.shape[0]

    actual = _empirical_observable_gram(
        latent,
        mode="mean",
        spatial_dims=1,
        max_mode=0,
        shrinkage=0.0,
    )

    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(actual, actual.conj().T, rtol=1e-6, atol=1e-6)
    assert float(jnp.min(jnp.linalg.eigvalsh(actual))) >= -1e-6


def test_empirical_gram_full_shrinkage_is_trace_scaled_identity():
    latent = (
        jax.random.normal(jax.random.key(20), (3, 2, 5, 3))
        + 1j * jax.random.normal(jax.random.key(21), (3, 2, 5, 3))
    )
    unshrunk = _empirical_observable_gram(
        latent,
        mode="mean",
        spatial_dims=1,
        max_mode=0,
        shrinkage=0.0,
    )
    shrunk = _empirical_observable_gram(
        latent,
        mode="mean",
        spatial_dims=1,
        max_mode=0,
        shrinkage=1.0,
    )
    scale = jnp.trace(unshrunk).real / unshrunk.shape[-1]

    np.testing.assert_allclose(
        shrunk,
        scale * jnp.eye(3, dtype=shrunk.dtype),
        rtol=1e-6,
        atol=1e-6,
    )


def test_fourier_gram_keeps_signed_low_modes_and_rejects_high_modes():
    resolution = 8
    grid = jnp.arange(resolution, dtype=jnp.float32)

    def field(mode: int) -> jax.Array:
        wave = jnp.exp(2j * jnp.pi * mode * grid / resolution)
        channels = jnp.stack((wave, (1.0 + 2.0j) * wave), axis=-1)
        return channels[None, None]

    positive_low = _empirical_observable_gram(
        field(1),
        mode="fourier",
        spatial_dims=1,
        max_mode=1,
        shrinkage=0.0,
    )
    negative_low = _empirical_observable_gram(
        field(-1),
        mode="fourier",
        spatial_dims=1,
        max_mode=1,
        shrinkage=0.0,
    )
    high = _empirical_observable_gram(
        field(3),
        mode="fourier",
        spatial_dims=1,
        max_mode=1,
        shrinkage=0.0,
    )

    assert float(jnp.trace(positive_low).real) > 1.0
    np.testing.assert_allclose(
        negative_low,
        positive_low,
        rtol=2e-5,
        atol=2e-5,
    )
    np.testing.assert_allclose(high, jnp.zeros_like(high), atol=2e-11)
    np.testing.assert_allclose(
        positive_low,
        positive_low.conj().T,
        rtol=1e-6,
        atol=1e-6,
    )
    assert float(jnp.min(jnp.linalg.eigvalsh(positive_low))) >= -1e-6


class _InvariantModel:
    spatial_dims = 1

    def __init__(self):
        self.koopman = _unitary(aggregation_fn=lambda value: value.mean(axis=-2))


def _inactive_test_latent(model: _InvariantModel, *, drift: bool) -> jax.Array:
    koopman = model.koopman
    batch_size = 4
    trajectory_steps = 5
    spatial_points = 3
    key_inactive, key_delta, key_active = jax.random.split(
        jax.random.key(40),
        3,
    )
    candidate = jax.random.normal(
        key_inactive,
        (batch_size, koopman.dim),
        dtype=jnp.float32,
    ).astype(jnp.complex64)
    inactive = candidate @ _row_projector(koopman)
    active_modal = (
        jax.random.normal(
            key_active,
            (batch_size, trajectory_steps, koopman.S.num_eigvals),
        )
        + 0.5j
    )
    whitened = inactive[:, None] + koopman.S.Q.encode(active_modal)

    if drift:
        delta_candidate = jax.random.normal(
            key_delta,
            (batch_size, koopman.dim),
            dtype=jnp.float32,
        ).astype(jnp.complex64)
        inactive_delta = delta_candidate @ _row_projector(koopman)
        time = jnp.linspace(0.0, 1.0, trajectory_steps)
        whitened = whitened + time[None, :, None] * inactive_delta[:, None]

    context = koopman.R.decode(whitened)
    return jnp.broadcast_to(
        context[:, :, None],
        (batch_size, trajectory_steps, spatial_points, koopman.dim),
    )


def test_inactive_drift_is_zero_for_trajectory_constants_and_positive_for_drift():
    model = _InvariantModel()
    constant = _inactive_test_latent(model, drift=False)
    drifting = _inactive_test_latent(model, drift=True)

    constant_values = _inactive_drift_regularization(
        model,
        constant,
        min_variance_ratio=0.0,
        noncollapse_weight=0.0,
    )
    drifting_values = _inactive_drift_regularization(
        model,
        drifting,
        min_variance_ratio=0.0,
        noncollapse_weight=0.0,
    )

    constant_loss, constant_ratio, _, within, between, _ = constant_values
    drifting_loss, drifting_ratio, *_ = drifting_values
    assert float(between) > 1e-4
    assert float(within) < 2e-10
    assert float(constant_loss) < 2e-9
    assert float(constant_ratio) < 2e-9
    assert float(drifting_loss) > 1e-3
    assert float(drifting_ratio) > 1e-3


def test_inactive_drift_collapsed_case_is_finite_and_activates_noncollapse_loss():
    model = _InvariantModel()
    collapsed = jnp.zeros((3, 4, 2, model.koopman.dim), dtype=jnp.complex64)

    values = _inactive_drift_regularization(
        model,
        collapsed,
        min_variance_ratio=0.1,
        noncollapse_weight=0.5,
    )

    assert all(bool(jnp.isfinite(value)) for value in values)
    loss, drift_ratio, noncollapse_loss, within, between, variance_ratio = values
    np.testing.assert_allclose(drift_ratio, 0.0, atol=1e-7)
    np.testing.assert_allclose(noncollapse_loss, 1.0, atol=1e-7)
    np.testing.assert_allclose(loss, 0.5, atol=1e-7)
    np.testing.assert_allclose(within, 0.0, atol=1e-7)
    np.testing.assert_allclose(between, 0.0, atol=1e-7)
    np.testing.assert_allclose(variance_ratio, 0.0, atol=1e-7)


def test_invariant_regularizer_is_added_without_becoming_a_path_weight():
    class Model:
        spatial_dims = 1
        latent_state_kind = "function"

        def __init__(self):
            self.koopman = _unitary(
                aggregation_fn=lambda value: value.mean(axis=-2)
            )

        def encode(self, values):
            return values

        def rollout_with_latent(self, u0, *, rollout_schedule, **kwargs):
            del kwargs
            steps = sum(rollout_schedule)
            prediction = jnp.broadcast_to(
                u0[:, None],
                (u0.shape[0], steps, *u0.shape[1:]),
            )
            return prediction, prediction

    config = ConfigDict(
        {
            "dataloader": {"num_steps": 2},
            "loss_fn": {
                "error_metric": "mse",
                "backprop_steps": 2,
                "rollout_paths": "2",
                "invariant_regularizer": "inactive_drift",
                "invariant_regularizer_weight": 0.4,
                "invariant_min_variance_ratio": 0.05,
                "invariant_noncollapse_weight": 1.0,
            },
        }
    )
    loss_fn = loss_fn_gukno(config)
    model = Model()
    u0 = jax.random.normal(jax.random.key(50), (3, 5, 4)).astype(
        jnp.complex64
    )
    trajectory = jnp.stack((u0 + 0.1, u0 + 0.2), axis=1)
    weights = {
        "physical_prediction_loss_path_2": 1.0,
        "koopman_prediction_loss_path_2": 2.0,
    }

    total, (terms, metrics) = loss_fn(
        model,
        (u0, trajectory),
        weights=weights,
        ema_model=model,
    )
    weighted_paths = sum(terms[name] * weight for name, weight in weights.items())
    expected = (
        weighted_paths
        + 0.4 * terms["invariant_regularizer_loss"]
    )

    np.testing.assert_allclose(total, expected, rtol=2e-6, atol=2e-6)
    assert set(loss_fn.required_weight_names) == set(weights)
    assert "invariant_drift_ratio" in metrics
    assert bool(jnp.isfinite(total))
