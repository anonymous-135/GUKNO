from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from flax import nnx
import jax
import numpy as np
import safetensors.numpy

from examples.utils.model_factories import get_model_factory
from examples.utils.model_ids import model_path_from_id, saved_model_ids
from examples.utils.model_io import (
    export_rollout,
    load_model_export,
    reference_input,
    reference_path,
    rollout_function,
    save_model_export,
    weights_path,
)
from examples.utils.problem_specs import get_problem_spec
from examples.utils.training import parse_train_args, prepare_config

CASES = (
    ("gukno", "kdv"),
    ("fno_stepper", "kdv"),
    ("hnko", "kdv"),
    ("eno", "kdv"),
    ("gukno", "nls"),
    ("gukno", "zk"),
)

# Runs without this repository on the path.
STANDALONE = """
import sys
import numpy as np
from jax import export
with open(sys.argv[1], "rb") as file:
    rollout = export.deserialize(bytearray(file.read()))
np.save(sys.argv[3], np.asarray(rollout.call(np.load(sys.argv[2]))))
assert not {"gukno", "examples", "flax"} & {m.split(".")[0] for m in sys.modules}
"""


def _save(directory, model_name, problem, run="run-01.02-10.00"):
    args, config = parse_train_args(["--problem", problem, "--model", model_name])
    spec = get_problem_spec(problem)
    prepare_config(config, args, spec)
    # Different values than the loader's fresh build, so loading must fill them.
    seed = config.seed + 7
    model = get_model_factory(model_name)(
        spec, config.arch, rngs=nnx.Rngs(params=seed, dropout=seed + 1)
    )
    model.eval()
    path = save_model_export(
        model,
        Path(directory) / f"{model_name}_{problem}_{run}",
        problem=problem,
        model_name=model_name,
        config=config,
    )
    return model, path


def _arrays(model):
    state = nnx.state(model, nnx.Not(nnx.RngState))
    return [np.asarray(leaf) for leaf in jax.tree.leaves(state)]


class ModelExportTest(unittest.TestCase):
    def test_saved_models_reload_with_identical_predictions(self):
        for model_name, problem in CASES:
            with self.subTest(model=model_name, problem=problem):
                with TemporaryDirectory() as directory:
                    model, path = _save(directory, model_name, problem)
                    self.assertTrue(path.name.endswith("10.00.json"))
                    # Loading checks the reference predictions.
                    restored = load_model_export(path, tolerance=0.0)
                    for actual, expected in zip(
                        _arrays(restored), _arrays(model), strict=True
                    ):
                        np.testing.assert_array_equal(actual, expected)
                    # The compiled reference agrees with ordinary evaluation.
                    reference = safetensors.numpy.load_file(reference_path(path))
                    direct = np.asarray(
                        restored.inference(reference["u0"], reference["times"])
                    )
                    np.testing.assert_allclose(
                        direct, reference["expected"], rtol=1e-3, atol=1e-4
                    )

    def test_exported_rollout_runs_without_the_repository(self):
        # An export can only be checked on one of its own platforms.
        current = "cuda" if jax.default_backend() == "gpu" else "cpu"
        for model_name, problem in CASES:
            with self.subTest(model=model_name, problem=problem):
                with TemporaryDirectory() as directory:
                    model, path = _save(directory, model_name, problem)
                    output, difference = export_rollout(
                        path, num_steps=12, platforms=(current,)
                    )
                    self.assertEqual(difference, 0.0)
                    # A batch size other than the reference's (the default, 1).
                    u0 = reference_input(get_problem_spec(problem))[:1]
                    times = json.loads(path.read_text())["dt"] * np.arange(1, 13)
                    expected = np.asarray(rollout_function(model, times)(u0))
                    np.save(Path(directory) / "u0.npy", u0)
                    subprocess.run(
                        [
                            sys.executable,
                            "-I",
                            "-c",
                            STANDALONE,
                            str(output),
                            "u0.npy",
                            "prediction.npy",
                        ],
                        cwd=directory,
                        check=True,
                    )
                    actual = np.load(Path(directory) / "prediction.npy")
                    self.assertEqual(actual.shape[:2], (1, 12))
                    np.testing.assert_allclose(
                        actual, expected, rtol=1e-4, atol=1e-5
                    )

    def test_predictions_that_differ_from_the_reference_are_reported(self):
        with TemporaryDirectory() as directory:
            _, path = _save(directory, "gukno", "kdv")
            # An untrained model is insensitive to many weights, so alter the
            # saved predictions to stand in for a model that predicts otherwise.
            reference = safetensors.numpy.load_file(reference_path(path))
            reference["expected"] = reference["expected"] * 1.001
            safetensors.numpy.save_file(reference, reference_path(path))
            with self.assertRaisesRegex(ValueError, "does not reproduce"):
                load_model_export(path)
            load_model_export(path, verify=False)

            arrays = safetensors.numpy.load_file(weights_path(path))
            name = next(iter(arrays))
            del arrays[name]
            safetensors.numpy.save_file(arrays, weights_path(path))
            with self.assertRaisesRegex(ValueError, "do not match"):
                load_model_export(path)

    def test_results_find_both_formats_and_prefer_the_portable_one(self):
        with TemporaryDirectory() as root:
            models = Path(root) / "models"
            models.mkdir()
            both = "gukno_kdv_a-01.02-10.00"
            portable = "gukno_kdv_b-01.02-10.00"
            pickled = "gukno_kdv_c-01.02-10.00"
            for name in (
                f"{both}.pkl",
                f"{both}.json",
                f"{both}.safetensors",
                f"{portable}.json",
                f"{portable}.safetensors",
                f"{portable}.reference.safetensors",
                f"{pickled}.pkl",
                "gukno_kdv_unrelated.json",
            ):
                (models / name).touch()

            self.assertEqual(
                saved_model_ids(root, "gukno_kdv_*"), [both, portable, pickled]
            )
            self.assertEqual(
                model_path_from_id(root, both).name, f"{both}.json"
            )
            self.assertEqual(
                model_path_from_id(root, pickled).name, f"{pickled}.pkl"
            )


if __name__ == "__main__":
    unittest.main()
