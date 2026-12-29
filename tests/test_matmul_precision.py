from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import unittest

SOURCE = Path(__file__).resolve().parents[1] / "src"


def _precision_after(statements, **environment):
    """The JAX precision setting in a fresh process."""
    env = {
        key: value
        for key, value in os.environ.items()
        if key != "JAX_DEFAULT_MATMUL_PRECISION"
    }
    env.update(environment, PYTHONPATH=str(SOURCE))
    code = f"{statements}; print(jax.config.jax_default_matmul_precision)"
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.split()[-1]


class MatmulPrecisionTest(unittest.TestCase):
    def test_full_precision_in_either_import_order(self):
        for statements in ("import gukno, jax", "import jax; import gukno"):
            with self.subTest(statements=statements):
                self.assertEqual(_precision_after(statements), "highest")

    def test_the_environment_variable_takes_precedence(self):
        for statements in ("import gukno, jax", "import jax; import gukno"):
            with self.subTest(statements=statements):
                self.assertEqual(
                    _precision_after(
                        statements, JAX_DEFAULT_MATMUL_PRECISION="default"
                    ),
                    "default",
                )

    def test_importing_gukno_does_not_import_jax(self):
        code = "import sys, gukno.cli_shortcuts; assert 'jax' not in sys.modules"
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONPATH": str(SOURCE)},
            check=True,
        )


if __name__ == "__main__":
    unittest.main()
