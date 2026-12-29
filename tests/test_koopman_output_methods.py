from __future__ import annotations

import os
import unittest

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from gukno.networks.gukno import GUKNO


def _model(
    rollout_type: str,
    *,
    eigval_network: bool = False,
    eigval_refresh_mode: str = "rollout",
    koopman_matrix: str = "unitary_factorized",
    complex_valued: bool = False,
) -> GUKNO:
    model = GUKNO(
        koopman_dim=4,
        spatial_dims=1,
        channels=1,
        rank=1.0,
        koopman_matrix=koopman_matrix,
        complex_valued=complex_valued,
        autoencoder_type="fno",
        rollout_type=rollout_type,
        eigval_refresh_mode=eigval_refresh_mode,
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
            "positional_encoding_args": {"num_frequencies": 1},
            "functional_args": {"num_frequencies": 1},
        },
        eigval_network=eigval_network,
        gram_matrix=False,
        rngs=nnx.Rngs(params=0, dropout=1),
    )
    model.eval()
    return model


def _assert_tree_allclose(test: unittest.TestCase, expected, actual):
    expected_leaves = jax.tree.leaves(expected)
    actual_leaves = jax.tree.leaves(actual)
    test.assertEqual(len(expected_leaves), len(actual_leaves))
    for expected_leaf, actual_leaf in zip(
        expected_leaves,
        actual_leaves,
        strict=True,
    ):
        np.testing.assert_allclose(actual_leaf, expected_leaf, rtol=1e-6, atol=1e-7)


class KoopmanOutputMethodsTest(unittest.TestCase):
    def _compare_methods(self, rollout_type: str):
        model = _model(rollout_type)
        u = jnp.linspace(-1.0, 1.0, 16, dtype=jnp.float32).reshape(2, 8, 1)
        kwargs = {
            "koopman_steps": 2,
            "repeat_steps": 2,
            "dt": 1.0,
            "rollout_type": rollout_type,
        }

        direct_u, direct_latent = model.rollout_with_latent(u, **kwargs)

        legacy_u = model(u, sow=True, **kwargs)
        legacy_state = nnx.as_pure(nnx.pop(model, nnx.Intermediate))
        legacy_latent = model.latent_state.flatten_rollout(
            legacy_state.u_koopman
        )

        @nnx.capture(nnx.Intermediate)
        def captured_forward(model, u):
            return model(u, sow=True, **kwargs)

        captured_u, captured_state = captured_forward(model, u)
        captured_latent = model.latent_state.flatten_rollout(
            nnx.as_pure(captured_state).u_koopman
        )

        self.assertEqual(direct_u.shape, (2, 4, 8, 1))
        self.assertEqual(direct_latent.shape, (2, 4, 8, 4))
        _assert_tree_allclose(self, direct_u, legacy_u)
        _assert_tree_allclose(self, direct_latent, legacy_latent)
        _assert_tree_allclose(self, direct_u, captured_u)
        _assert_tree_allclose(self, direct_latent, captured_latent)
        self.assertEqual(len(nnx.state(model, nnx.Intermediate)), 0)

    def test_physical_rollout_methods_match(self):
        self._compare_methods("physical")

    def test_latent_rollout_methods_match(self):
        self._compare_methods("latent")

    def test_scalar_equidistant_plan_matches_time_array_inference(self):
        model = _model("physical")
        u = jnp.linspace(-1.0, 1.0, 16, dtype=jnp.float32).reshape(2, 8, 1)
        dt = 0.25
        t = jnp.arange(1, 5, dtype=jnp.float32) * dt

        for rollout_type, dt_koop in (
            ("physical", 0.5),
            ("latent", 0.5),
            ("no_rollout", None),
        ):
            expected = model.inference(
                u,
                t,
                dt_koop=dt_koop,
                rollout_type=rollout_type,
            )
            actual = model.rollout_equidistant(
                u,
                num_steps=len(t),
                dt=dt,
                dt_koop=dt_koop,
                rollout_type=rollout_type,
            )
            np.testing.assert_allclose(
                actual,
                expected,
                rtol=1e-6,
                atol=1e-7,
            )

    def test_discrete_equidistant_plan_uses_fixed_model_timestep(self):
        model = _model(
            "physical",
            koopman_matrix="unconstrained_complex",
        )
        u = jnp.linspace(-1.0, 1.0, 16, dtype=jnp.float32).reshape(2, 8, 1)
        fine_dt = 0.5 * model.dt
        fine_t = jnp.arange(1, 9, dtype=jnp.float32) * fine_dt

        for rollout_type, dt_koop in (
            ("physical", fine_dt),
            ("physical", model.dt),
            ("physical", 2.0 * model.dt),
            ("physical", 3.0 * model.dt),
            ("latent", 2.0 * model.dt),
            ("no_rollout", None),
        ):
            with self.subTest(rollout_type=rollout_type, dt_koop=dt_koop):
                expected = model.inference(
                    u,
                    fine_t,
                    dt_koop=dt_koop,
                    rollout_type=rollout_type,
                )
                actual = model.rollout_equidistant(
                    u,
                    num_steps=len(fine_t),
                    dt=fine_dt,
                    dt_koop=dt_koop,
                    rollout_type=rollout_type,
                )
                np.testing.assert_allclose(
                    actual,
                    expected,
                    rtol=1e-6,
                    atol=1e-7,
                )

        # A fixed-step matrix cannot re-encode after half of one learned step;
        # both requests therefore use the one-model-step physical boundary.
        half_step = model.inference(
            u,
            fine_t,
            dt_koop=fine_dt,
            rollout_type="physical",
        )
        one_step = model.inference(
            u,
            fine_t,
            dt_koop=model.dt,
            rollout_type="physical",
        )
        np.testing.assert_allclose(half_step, one_step, rtol=1e-6, atol=1e-7)
        at_zero = model.inference(u, jnp.asarray([0.0], dtype=jnp.float32))
        np.testing.assert_allclose(at_zero, u[:, None], rtol=1e-6, atol=1e-7)
        one_model_step = model(
            u,
            koopman_steps=1,
            repeat_steps=1,
            sow=False,
            dt=model.dt,
            rollout_type="physical",
        )[:, 0]
        np.testing.assert_allclose(
            half_step[:, 0],
            0.5 * (u + one_model_step),
            rtol=1e-6,
            atol=1e-7,
        )

    def test_discrete_interpolation_supports_native_complex_states(self):
        model = _model(
            "physical",
            koopman_matrix="unitary",
            complex_valued=True,
        )
        u_real = jnp.linspace(-1.0, 1.0, 16, dtype=jnp.float32).reshape(2, 8, 1)
        u = u_real + 0.25j * jnp.flip(u_real, axis=1)
        fine_dt = 0.5 * model.dt
        fine_t = jnp.arange(1, 5, dtype=jnp.float32) * fine_dt

        expected = model.inference(
            u,
            fine_t,
            dt_koop=model.dt,
            rollout_type="physical",
        )
        actual = model.rollout_equidistant(
            u,
            num_steps=len(fine_t),
            dt=fine_dt,
            dt_koop=model.dt,
            rollout_type="physical",
        )
        self.assertTrue(jnp.issubdtype(actual.dtype, jnp.complexfloating))
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)

    def test_discrete_inference_rejects_unknown_rollout_policy(self):
        model = _model(
            "physical",
            koopman_matrix="unconstrained_complex",
        )
        u = jnp.ones((1, 8, 1), dtype=jnp.float32)
        with self.assertRaisesRegex(ValueError, "rollout_type"):
            model.inference(
                u,
                jnp.asarray([model.dt], dtype=jnp.float32),
                rollout_type="unknown",
            )

    def test_coarse_endpoint_queries_match_discarded_fine_outputs(self):
        u = jnp.linspace(-1.0, 1.0, 16, dtype=jnp.float32).reshape(2, 8, 1)
        fine_dt = 0.125
        fine_t = jnp.arange(1, 9, dtype=jnp.float32) * fine_dt
        coarse_t = fine_t[1::2]

        for refresh_mode in ("rollout", "trajectory"):
            model = _model(
                "physical",
                eigval_network=True,
                eigval_refresh_mode=refresh_mode,
            )
            for rollout_type, dt_koop in (
                ("physical", 0.25),
                ("physical", 0.5),
                ("no_rollout", None),
            ):
                fine = model.inference(
                    u,
                    fine_t,
                    dt_koop=dt_koop,
                    rollout_type=rollout_type,
                )[:, 1::2]
                coarse = model.rollout_equidistant(
                    u,
                    num_steps=len(coarse_t),
                    dt=2 * fine_dt,
                    dt_koop=dt_koop,
                    rollout_type=rollout_type,
                )
                np.testing.assert_allclose(
                    coarse,
                    fine,
                    rtol=1e-6,
                    atol=1e-7,
                )

    def test_variable_schedule_matches_fixed_equal_blocks(self):
        model = _model("physical")
        u = jnp.linspace(-1.0, 1.0, 16, dtype=jnp.float32).reshape(2, 8, 1)

        fixed_u, fixed_latent = model.rollout_with_latent(
            u,
            koopman_steps=2,
            repeat_steps=2,
            dt=0.25,
        )
        scheduled_u, scheduled_latent = model.rollout_with_latent(
            u,
            koopman_steps=4,
            repeat_steps=1,
            dt=0.25,
            rollout_schedule=(2, 2),
        )

        _assert_tree_allclose(self, fixed_u, scheduled_u)
        _assert_tree_allclose(self, fixed_latent, scheduled_latent)

    def test_all_horizon_three_schedules_return_aligned_trajectories(self):
        model = _model("physical")
        u = jnp.linspace(-1.0, 1.0, 16, dtype=jnp.float32).reshape(2, 8, 1)

        for schedule in ((3,), (2, 1), (1, 2), (1, 1, 1)):
            physical, latent = model.rollout_with_latent(
                u,
                koopman_steps=3,
                repeat_steps=1,
                dt=0.25,
                rollout_schedule=schedule,
            )
            self.assertEqual(physical.shape, (2, 3, 8, 1))
            self.assertEqual(latent.shape, (2, 3, 8, 4))

    def test_dynamic_cut_masks_match_static_rollout_schedules(self):
        model = _model("physical")
        u = jnp.linspace(-1.0, 1.0, 16, dtype=jnp.float32).reshape(2, 8, 1)
        cases = {
            (3,): (False, False, False),
            (2, 1): (False, True, False),
            (1, 2): (True, False, False),
            (1, 1, 1): (True, True, False),
        }
        for schedule, cut_mask in cases.items():
            with self.subTest(schedule=schedule):
                expected = model.rollout_with_latent(
                    u,
                    dt=0.25,
                    rollout_schedule=schedule,
                )
                actual = model.rollout_with_cut_mask(
                    u,
                    jnp.asarray(cut_mask),
                    dt=0.25,
                )
                _assert_tree_allclose(self, expected, actual)

    def test_boundary_truncation_does_not_change_forward_values(self):
        model = _model("physical")
        u = jnp.linspace(-1.0, 1.0, 16, dtype=jnp.float32).reshape(2, 8, 1)
        normal = model.rollout_with_latent(
            u,
            dt=0.25,
            rollout_schedule=(1, 2),
        )
        truncated = model.rollout_with_latent(
            u,
            dt=0.25,
            rollout_schedule=(1, 2),
            truncate_rollout_boundaries=True,
        )
        _assert_tree_allclose(self, normal, truncated)

    def test_variable_schedule_requires_physical_rollout(self):
        model = _model("latent")
        u = jnp.ones((2, 8, 1), dtype=jnp.float32)
        with self.assertRaisesRegex(ValueError, "rollout_type='physical'"):
            model.rollout_with_latent(
                u,
                rollout_schedule=(2, 1),
            )

    def test_truncated_gradients_require_schedule_boundaries(self):
        model = _model("physical")
        u = jnp.ones((2, 8, 1), dtype=jnp.float32)
        with self.assertRaisesRegex(ValueError, "missing boundaries"):
            model.rollout_with_latent(
                u,
                backprop_steps=2,
                rollout_schedule=(3, 1),
            )


if __name__ == "__main__":
    unittest.main()
