from __future__ import annotations

import unittest

import jax
import numpy as np

from gukno.utils.rollout_schedules import (
    ordered_compositions,
    parse_rollout_composition_weights,
    parse_rollout_compositions,
    rollout_schedule_label,
    sample_rollout_cut_mask,
)


class RolloutSchedulesTest(unittest.TestCase):
    def test_horizon_three_ordered_compositions(self):
        self.assertEqual(
            ordered_compositions(3),
            ((3,), (2, 1), (1, 2), (1, 1, 1)),
        )

    def test_all_parser_uses_total_horizon(self):
        self.assertEqual(
            parse_rollout_compositions("all", total_steps=3),
            ((3,), (2, 1), (1, 2), (1, 1, 1)),
        )

    def test_explicit_parser_deduplicates_without_reordering(self):
        self.assertEqual(
            parse_rollout_compositions(
                "1,2;3;1,2;2,1",
                total_steps=3,
            ),
            ((1, 2), (3,), (2, 1)),
        )

    def test_empty_value_preserves_legacy_rollout(self):
        self.assertEqual(
            parse_rollout_compositions("", total_steps=3),
            (),
        )

    def test_invalid_total_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "expected 3"):
            parse_rollout_compositions("2;1,1", total_steps=3)

    def test_composition_weights_default_to_uniform(self):
        self.assertEqual(
            parse_rollout_composition_weights("", num_schedules=4),
            (0.25, 0.25, 0.25, 0.25),
        )

    def test_composition_weights_are_normalized(self):
        self.assertEqual(
            parse_rollout_composition_weights("1,3", num_schedules=2),
            (0.25, 0.75),
        )

    def test_composition_weights_validate_length_and_sign(self):
        with self.assertRaisesRegex(ValueError, "2 schedules"):
            parse_rollout_composition_weights("1", num_schedules=2)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            parse_rollout_composition_weights("1,-1", num_schedules=2)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            parse_rollout_composition_weights("0,0", num_schedules=2)

    def test_weights_require_compositions(self):
        with self.assertRaisesRegex(ValueError, "require rollout compositions"):
            parse_rollout_composition_weights("1", num_schedules=0)

    def test_schedule_label_is_metric_safe(self):
        self.assertEqual(rollout_schedule_label((1, 2, 1)), "1x2x1")

    def test_stratified_sampler_can_force_both_extremes(self):
        uninterrupted = sample_rollout_cut_mask(
            jax.random.key(0),
            total_steps=8,
            policy="stratified",
            uninterrupted_probability=1.0,
            stepwise_probability=0.0,
        )
        stepwise = sample_rollout_cut_mask(
            jax.random.key(1),
            total_steps=8,
            policy="stratified",
            uninterrupted_probability=0.0,
            stepwise_probability=1.0,
        )
        np.testing.assert_array_equal(uninterrupted, np.zeros(8, dtype=bool))
        np.testing.assert_array_equal(
            stepwise,
            np.asarray([True] * 7 + [False]),
        )

    def test_uniform_sampler_has_one_boundary_decision_per_interval(self):
        mask = sample_rollout_cut_mask(
            jax.random.key(0),
            total_steps=8,
            policy="uniform",
        )
        self.assertEqual(mask.shape, (8,))
        self.assertFalse(bool(mask[-1]))


if __name__ == "__main__":
    unittest.main()
