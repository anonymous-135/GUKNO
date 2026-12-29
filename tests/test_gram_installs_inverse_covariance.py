import jax.numpy as jnp
import numpy as np
from flax import nnx

from gukno.matrices.cholesky import CholeskyMatrix
from gukno.training.gram_calibration import (
    install_observable_gram,
    inverse_covariance_metric,
)


def test_installer_puts_the_inverse_covariance_in_the_model():
    rng = np.random.default_rng(0)
    factor = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    covariance = factor @ factor.conj().T + np.eye(3)
    second_moment = covariance.conj()  # what calibration estimates

    class _Koopman(nnx.Module):
        def __init__(self):
            self.R = CholeskyMatrix(
                3, param_dtype=jnp.complex64, trainable=False, rngs=nnx.Rngs(0)
            )

    class _Model(nnx.Module):
        def __init__(self):
            self.koopman = _Koopman()

    model = _Model()
    install_observable_gram(model, second_moment)
    installed = np.asarray(model.koopman.R.gram_matrix)

    expected = np.linalg.inv(covariance)
    expected *= 3 / np.trace(expected).real
    np.testing.assert_allclose(installed, expected, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(installed, inverse_covariance_metric(second_moment), rtol=1e-4, atol=1e-5)
