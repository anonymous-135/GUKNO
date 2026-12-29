"""KNO's reconstruction term: summed over the rollout (the authors') or averaged."""

from flax import nnx
import jax.numpy as jnp
import numpy as np
import pytest

from baselines.kno import KNO
from examples.utils.problem_specs import get_problem_spec
from examples.utils.training import get_loss_fn_for_model, parse_train_args, prepare_config


def _terms(reduction=None, steps=3):
    argv = ["--problem", "kdv", "--model", "kno",
            "--loss_fn.koopman_steps", str(steps), "--loss_fn.backprop_steps", "2"]
    if reduction is not None:
        argv += ["--loss_fn.reconstruction_reduction", reduction]
    args, config = parse_train_args(argv)
    prepare_config(config, args, get_problem_spec("kdv"))
    model = KNO(operator_size=8, modes=4, decompose=2, rngs=nnx.Rngs(0))
    rng = np.random.default_rng(3)
    u0 = jnp.asarray(rng.standard_normal((2, 64, 1)), dtype=jnp.float32)
    traj = jnp.asarray(rng.standard_normal((2, steps, 64, 1)), dtype=jnp.float32)
    total, (terms, _) = get_loss_fn_for_model("kno")(config)(model, (u0, traj), None)
    return total, terms


def test_mean_reduction_divides_the_summed_reconstruction_by_the_horizon():
    _, summed = _terms()
    total, mean = _terms("mean")
    np.testing.assert_allclose(mean["reconstruction_loss"], summed["reconstruction_loss"] / 3,
                               rtol=1e-6)
    np.testing.assert_allclose(mean["u_loss"], summed["u_loss"], rtol=1e-6)
    np.testing.assert_allclose(total, 5 * mean["u_loss"] + 0.5 * mean["reconstruction_loss"],
                               rtol=1e-6)


def test_unknown_reduction_is_rejected():
    with pytest.raises(ValueError):
        _terms("max")
