from __future__ import annotations

import unittest

from gukno.utils.device_selection import (
    CUDA_VISIBLE_DEVICES_ENV,
    select_gpu_from_argv,
)


class DeviceSelectionTest(unittest.TestCase):
    def test_gpu_argument_overrides_visible_devices(self):
        environment = {CUDA_VISIBLE_DEVICES_ENV: "7"}

        selected = select_gpu_from_argv(
            ["--problem", "kdv", "--gpu", "3"],
            environment,
        )

        self.assertEqual(selected, 3)
        self.assertEqual(environment[CUDA_VISIBLE_DEVICES_ENV], "3")

    def test_equals_syntax_is_supported(self):
        environment: dict[str, str] = {}

        selected = select_gpu_from_argv(["--gpu=2"], environment)

        self.assertEqual(selected, 2)
        self.assertEqual(environment[CUDA_VISIBLE_DEVICES_ENV], "2")

    def test_missing_gpu_preserves_environment(self):
        environment = {CUDA_VISIBLE_DEVICES_ENV: "1,2"}

        selected = select_gpu_from_argv(["--seed", "4"], environment)

        self.assertIsNone(selected)
        self.assertEqual(environment[CUDA_VISIBLE_DEVICES_ENV], "1,2")

    def test_negative_gpu_is_rejected(self):
        with self.assertRaises(SystemExit):
            select_gpu_from_argv(["--gpu", "-1"], {})


if __name__ == "__main__":
    unittest.main()
