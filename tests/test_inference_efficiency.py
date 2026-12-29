from __future__ import annotations

import os
import unittest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from unittest.mock import patch

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from gukno.networks.gukno import GUKNO


def _resolution(model, u):
    return u.shape[-model.spatial_dims - 1 : -1]


def _decode_evolved(model, u, t):
    encoded = model.encode(u)
    evolved = model.evolve_latent(encoded, t)
    return model.decode(evolved, resolution=_resolution(model, u))


def _legacy_windowed(model, u_0, t, *, dt_koop, rollout_type):
    bins = jnp.maximum(jnp.ceil(t / dt_koop).astype(int) - 1, 0)
    unique_bins = jnp.unique(bins)
    ratio = float(dt_koop) / float(model.dt)
    rounded_steps = int(round(ratio))
    koopman_steps = (
        rounded_steps
        if rounded_steps > 0 and abs(ratio - rounded_steps) <= 1e-5
        else None
    )
    dt_koop_step = jnp.asarray([dt_koop], dtype=t.dtype)

    if rollout_type == "latent":
        anchor = model.encode(u_0)

        def advance(value):
            time = (
                dt_koop_step
                if koopman_steps is None
                else jnp.linspace(
                    model.dt,
                    model.dt * koopman_steps,
                    koopman_steps,
                )
            )
            return model.latent_state.last_step(
                model.evolve_latent(value, time)
            )

        def predict(value, chunk):
            evolved = model.evolve_latent(value, chunk)
            return model.decode(evolved, resolution=_resolution(model, u_0))

    else:
        anchor = u_0

        def advance(value):
            if koopman_steps is None:
                return _decode_evolved(model, value, dt_koop_step).squeeze(1)
            return model(
                value,
                koopman_steps=koopman_steps,
                repeat_steps=1,
                sow=False,
                dt=model.dt,
            )[:, -1]

        def predict(value, chunk):
            return _decode_evolved(model, value, chunk)

    predictions = []
    current_bin = 0
    for index, bin_index in enumerate(unique_bins):
        bin_index = int(bin_index)
        while current_bin < bin_index:
            anchor = advance(anchor)
            current_bin += 1
        chunk = t[bins == bin_index] - bin_index * dt_koop
        predictions.append(predict(anchor, chunk))
        if index < len(unique_bins) - 1:
            anchor = advance(anchor)
            current_bin += 1

    return jnp.concatenate(predictions, axis=1)


def _model(*, refresh="rollout", context="full", perturb=False):
    model = GUKNO(
        koopman_dim=8,
        spatial_dims=1,
        channels=1,
        rank=0.75,
        koopman_matrix="unitary_factorized",
        complex_valued=False,
        gram_matrix=False,
        eigval_network=True,
        eigval_refresh_mode=refresh,
        eigval_context_mode=context,
        stiefel_method="muon",
        dt=0.1,
        dt_koop=0.2,
        rollout_type="physical",
        encoder_args={
            "hidden_dim": 8,
            "modes": 4,
            "num_layers": 1,
            "norm": None,
        },
        autoencoder_args={
            "num_layers": 1,
            "channel_lift": "zero_pad",
            "channel_mixing": "lu",
            "coupling_type": "additive",
            "resolution": (8,),
        },
        rngs=nnx.Rngs(params=0, dropout=1),
    )
    if perturb:
        # An untrained model has identity couplings and nearly constant
        # eigenvalues, so give the parameters a random offset. The Stiefel
        # matrix is left as it is, since it has to stay orthonormal.
        params, treedef = jax.tree_util.tree_flatten_with_path(
            nnx.state(model, nnx.Param)
        )
        shifted = [
            leaf
            if "stiefel" in jax.tree_util.keystr(path)
            else leaf
            + 0.3
            * jax.random.normal(jax.random.key(i), leaf.shape).astype(leaf.dtype)
            for i, (path, leaf) in enumerate(params)
        ]
        nnx.update(model, jax.tree.unflatten(treedef, shifted))
    model.eval()
    return model


U_0 = jnp.linspace(-1.0, 1.0, 16).reshape(2, 8, 1)


def _predict(model, times, rollout_type, dt_koop=0.2):
    prediction = np.asarray(
        model.inference(
            U_0,
            jnp.asarray(times, jnp.float32),
            dt_koop=dt_koop,
            rollout_type=rollout_type,
        )
    )
    # NaNs would compare equal to each other and hide a failure.
    assert np.all(np.isfinite(prediction))
    return prediction


class InferenceEfficiencyTest(unittest.TestCase):
    def test_irregular_times_agree_with_the_regular_grid(self):
        grid = 0.1 * np.arange(1, 13)
        keep = np.asarray([0, 1, 3, 4, 7, 8, 11])
        for refresh in ("rollout", "trajectory"):
            model = _model(refresh=refresh, perturb=True)
            for rollout_type in ("physical", "latent"):
                with self.subTest(refresh=refresh, rollout_type=rollout_type):
                    regular = _predict(model, grid, rollout_type)
                    irregular = _predict(model, grid[keep], rollout_type)
                    np.testing.assert_allclose(
                        irregular, regular[:, keep], rtol=1e-4, atol=1e-5
                    )

    def test_test_model_distinguishes_the_refresh_modes(self):
        # Otherwise the agreement above could hold for the wrong eigenvalues.
        times = [0.15, 0.55, 1.15]
        for rollout_type in ("physical", "latent"):
            with self.subTest(rollout_type=rollout_type):
                refreshed = _predict(
                    _model(refresh="rollout", perturb=True), times, rollout_type
                )
                fixed = _predict(
                    _model(refresh="trajectory", perturb=True), times, rollout_type
                )
                self.assertGreater(np.abs(refreshed - fixed).max(), 1e-3)

    def test_times_may_have_any_order(self):
        model = _model(refresh="trajectory", perturb=True)
        times = np.asarray([0.05, 0.33, 0.4, 0.71, 1.3])
        order = np.asarray([3, 0, 4, 2, 1])
        for rollout_type in ("physical", "latent"):
            with self.subTest(rollout_type=rollout_type):
                np.testing.assert_array_equal(
                    _predict(model, times[order], rollout_type),
                    _predict(model, times, rollout_type)[:, order],
                )

    def test_one_compilation_serves_every_set_of_times(self):
        model = _model(perturb=True)
        traces = []
        original = model.encode.__func__

        def counting_encode(self, *args, **kwargs):
            traces.append(None)
            return original(self, *args, **kwargs)

        with patch.object(type(model), "encode", counting_encode):
            _predict(model, [0.05, 0.31, 0.52], "latent")
            first = len(traces)
            _predict(model, [0.9, 2.17, 6.4], "latent")
        self.assertGreater(first, 0)
        self.assertEqual(len(traces), first)

    def test_invalid_times_are_rejected(self):
        model = _model()
        for times in ([0.1, np.nan, 0.5], []):
            with self.subTest(times=times):
                with self.assertRaisesRegex(ValueError, "finite"):
                    _predict(model, times, "latent")

    def test_compiled_window_plan_matches_legacy_python_windows(self):
        u_0 = jnp.linspace(-1.0, 1.0, 16).reshape(2, 8, 1)
        t = jnp.asarray([0.05, 0.15, 0.25, 0.38], dtype=jnp.float32)

        for rollout_type in ("physical", "latent"):
            for dt_koop in (0.2, 0.23):
                with self.subTest(
                    rollout_type=rollout_type,
                    dt_koop=dt_koop,
                ):
                    model = _model()
                    expected = _legacy_windowed(
                        model,
                        u_0,
                        t,
                        dt_koop=dt_koop,
                        rollout_type=rollout_type,
                    )
                    actual = model.inference(
                        u_0,
                        t,
                        dt_koop=dt_koop,
                        rollout_type=rollout_type,
                    )
                    self.assertEqual(actual.shape, expected.shape)
                    self.assertLess(
                        float(jnp.max(jnp.abs(actual - expected))),
                        1e-6,
                    )


if __name__ == "__main__":
    unittest.main()
