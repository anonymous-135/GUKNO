from __future__ import annotations

import unittest
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.gukno import get_config
from gukno.training.loop import wandb_run_config


class WandbRunConfigTest(unittest.TestCase):
    def test_configdict_is_converted_and_channel_mixing_is_flat(self):
        config = get_config()
        config.arch.autoencoder_args.channel_mixing = "lu_learnable"

        result = wandb_run_config(config)

        self.assertNotIn("_fields", result)
        self.assertIsInstance(result["arch"], dict)
        self.assertIsInstance(result["arch"]["autoencoder_args"], dict)
        self.assertEqual(
            result["arch"]["autoencoder_args"]["channel_mixing"],
            "lu_learnable",
        )
        self.assertEqual(result["channel_mixing"], "lu_learnable")


if __name__ == "__main__":
    unittest.main()
