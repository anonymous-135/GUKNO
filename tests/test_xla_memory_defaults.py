from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest

from gukno.utils.device_selection import CUDA_VISIBLE_DEVICES_ENV
from gukno.utils.xla_memory import (
    XLA_MEMORY_FRACTION_ENV,
    set_default_xla_memory_fraction,
)


class XLAMemoryDefaultsTest(unittest.TestCase):
    def test_measured_problems_receive_problem_specific_defaults(self):
        for problem, expected in {
            "kdv": "0.90",
            "nls": "0.90",
            "zk": "0.90",
        }.items():
            with self.subTest(problem=problem):
                environment: dict[str, str] = {}

                effective = set_default_xla_memory_fraction(
                    problem,
                    environment,
                )

                self.assertEqual(effective, expected)
                self.assertEqual(
                    environment[XLA_MEMORY_FRACTION_ENV],
                    expected,
                )

    def test_explicit_environment_override_is_preserved(self):
        for problem in ("kdv", "nls", "zk"):
            with self.subTest(problem=problem):
                environment = {XLA_MEMORY_FRACTION_ENV: "0.35"}

                effective = set_default_xla_memory_fraction(
                    problem,
                    environment,
                )

                self.assertEqual(effective, "0.35")
                self.assertEqual(
                    environment,
                    {XLA_MEMORY_FRACTION_ENV: "0.35"},
                )

    def test_unmeasured_problems_leave_environment_untouched(self):
        for problem in ("ce", "sw", "unknown"):
            with self.subTest(problem=problem):
                environment = {"EXISTING": "value"}

                effective = set_default_xla_memory_fraction(
                    problem,
                    environment,
                )

                self.assertIsNone(effective)
                self.assertEqual(environment, {"EXISTING": "value"})

    def test_first_default_wins_within_one_process(self):
        environment: dict[str, str] = {}

        self.assertEqual(
            set_default_xla_memory_fraction("kdv", environment),
            "0.90",
        )
        self.assertEqual(
            set_default_xla_memory_fraction("zk", environment),
            "0.90",
        )
        self.assertEqual(environment[XLA_MEMORY_FRACTION_ENV], "0.90")

    def test_entrypoint_sets_runtime_environment_before_importing_training(self):
        project_root = Path(__file__).resolve().parents[1]
        script = textwrap.dedent(
            f"""
            import importlib
            import importlib.abc
            import importlib.util
            import os
            from pathlib import Path
            import sys

            project_root = Path({str(project_root)!r})
            sys.path.insert(0, str(project_root))
            sys.path.insert(0, str(project_root / "src"))
            env_name = {XLA_MEMORY_FRACTION_ENV!r}
            gpu_env_name = {CUDA_VISIBLE_DEVICES_ENV!r}

            class TrainingLoader(importlib.abc.Loader):
                def create_module(self, spec):
                    return None

                def exec_module(self, module):
                    if os.environ.get(env_name) != "0.90":
                        raise AssertionError(
                            "XLA memory fraction was not set before "
                            "examples.utils.training was imported"
                        )
                    if os.environ.get(gpu_env_name) != "3":
                        raise AssertionError(
                            "GPU selection was not applied before "
                            "examples.utils.training was imported"
                        )
                    if "jax" in sys.modules:
                        raise AssertionError(
                            "JAX was imported before the XLA memory default"
                        )
                    module.run_training = lambda argv=None: argv

            class TrainingFinder(importlib.abc.MetaPathFinder):
                def find_spec(self, fullname, path=None, target=None):
                    if fullname == "examples.utils.training":
                        return importlib.util.spec_from_loader(
                            fullname,
                            TrainingLoader(),
                        )
                    return None

            sys.meta_path.insert(0, TrainingFinder())
            train = importlib.import_module("examples.train")
            if "examples.utils.training" in sys.modules:
                raise AssertionError("examples.train imported training eagerly")

            argv = [
                "--problem", "kdv", "--model", "gukno",
                "--seed", "17", "--gpu", "3",
            ]
            if train.main(argv) != argv:
                raise AssertionError("training entrypoint did not receive argv")
            """
        )
        environment = os.environ.copy()
        environment.pop(XLA_MEMORY_FRACTION_ENV, None)
        environment[CUDA_VISIBLE_DEVICES_ENV] = "7"

        result = subprocess.run(
            [sys.executable, "-c", script],
            cwd=project_root,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(
            result.returncode,
            0,
            msg=f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
