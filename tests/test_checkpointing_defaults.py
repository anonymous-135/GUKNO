from __future__ import annotations

import unittest

from configs.common import get_config


class CheckpointingDefaultsTest(unittest.TestCase):
    def test_checkpoint_saving_and_resume_are_enabled_by_default(self):
        config = get_config()

        self.assertTrue(config.checkpointing.enabled)
        self.assertTrue(config.checkpointing.load)
        self.assertEqual(config.checkpointing.save_interval_steps, 10_000)


if __name__ == "__main__":
    unittest.main()
