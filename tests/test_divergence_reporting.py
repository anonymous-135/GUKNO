"""A diverged model is reported as "NaN detected" (a result), not as a crash."""

import importlib.util
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from pathlib import Path
import sys

from flax import nnx
import numpy as np
import pytest

from gukno.training.gram_calibration import estimate_observable_gram

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("baseline_sweep_div", ROOT / "scripts" / "baseline_sweep.py")
sweep = importlib.util.module_from_spec(_spec)
sys.modules["baseline_sweep_div"] = sweep
_spec.loader.exec_module(sweep)


class _Identity(nnx.Module):
    def __init__(self):
        self.spatial_axes = (-2,)

    def encode(self, states):
        return states


@pytest.mark.parametrize("bad", (np.nan, np.inf))
def test_gram_calibration_of_a_diverged_encoder_reports_nan(bad):
    states = np.random.default_rng(0).normal(size=(4, 5, 7, 3)).astype(np.complex64)
    states[1, 2, 3, 0] = bad
    with pytest.raises(RuntimeError, match="NaN detected in Gram calibration"):
        estimate_observable_gram(_Identity(), [(states[:, 0], states[:, 1:])],
                                 condition_max=1e6, pooling="pointwise")


@pytest.mark.parametrize("line", ("NaN detected in validation metrics",
                                  "Infinity detected in validation metrics",
                                  "NaN detected in Gram calibration"))
def test_sweep_counts_every_nonfinite_abort_as_a_divergence(tmp_path, monkeypatch, line):
    monkeypatch.setattr(sweep, "LOGS", tmp_path)
    job = sweep.Job("fno_stepper", "kdv", 0, "x", ())
    (tmp_path / f"{job.name}.log").write_text(f"RuntimeError: {line}: ...\n")
    assert sweep._diverged(job, 0)
