import numpy as np
import pytest

from gukno.training.gram_calibration import (
    isotropically_loaded_gram,
    inverse_covariance_metric,
)


def _covariance_preserving_map(seed=0, dim=4):
    rng = np.random.default_rng(seed)

    def draw():
        return rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))

    factor = draw()
    covariance = factor @ factor.conj().T + np.eye(dim)
    root = np.linalg.cholesky(covariance)
    unitary = np.linalg.qr(draw())[0]
    return covariance, root @ unitary @ np.linalg.inv(root)


def test_inverse_covariance_is_preserved_by_a_distribution_preserving_map():
    covariance, step = _covariance_preserving_map()
    np.testing.assert_allclose(step @ covariance @ step.conj().T, covariance, rtol=1e-10)
    second_moment = covariance.conj()  # E[conj(z) z^T]

    metric = inverse_covariance_metric(second_moment)
    np.testing.assert_allclose(step.conj().T @ metric @ step, metric, rtol=1e-9, atol=1e-9)

    # The second moment itself (the coefficient Gram) is not preserved.
    assert np.linalg.norm(
        step.conj().T @ second_moment @ step - second_moment
    ) > 0.1 * np.linalg.norm(second_moment)


def test_inverse_covariance_keeps_trace_and_condition():
    covariance, _ = _covariance_preserving_map(seed=1)
    loaded, diagnostics = isotropically_loaded_gram(covariance.conj(), condition_max=10.0)
    metric = inverse_covariance_metric(loaded)
    assert np.trace(metric).real == pytest.approx(metric.shape[0])
    assert np.linalg.cond(metric) == pytest.approx(diagnostics["condition_number"], rel=1e-6)
