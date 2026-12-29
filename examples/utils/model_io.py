"""Portable model files that others can download to reproduce results.

A saved model ``<name>`` consists of

``<name>.safetensors``
    Every parameter and fixed array, including a fixed Gram factor.
``<name>.json``
    The configuration that builds the model, the time step, the code version, the
    library versions and the matrix multiplication precision.
``<name>.reference.safetensors``
    A fixed input, prediction times and the predictions of the saved model.

Loading runs no stored code. The model is rebuilt from the current source, its
arrays are filled in, and the reference predictions are recomputed, so that a
code or configuration change that alters predictions is reported.

``export_rollout`` additionally writes a ``jax.export`` file, which runs in JAX
without this repository.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import tempfile

import flax
from flax import nnx
import jax
from jax import export
import jax.numpy as jnp
from ml_collections import ConfigDict
import numpy as np
import safetensors.numpy

from examples.utils.model_factories import get_model_factory
from examples.utils.problem_specs import ProblemSpec, get_problem_spec
from gukno.matrices.lu import DerivedCache
from gukno.utils.run_config import (
    code_version,
    config_snapshot,
    write_json_atomically,
)

FORMAT_VERSION = 1
REFERENCE_STEPS = 8
REFERENCE_BATCH_SIZE = 2
# In tests on trained models, rounding differences were about 1e-4 or less and a
# wrong setting changed predictions by 2.5e-3 or more.
DEFAULT_TOLERANCE = 5e-4


def _sibling(metadata_path: Path, suffix: str) -> Path:
    # Replace only the final ".json", since run names contain dots.
    return metadata_path.parent / f"{metadata_path.name[: -len('.json')]}{suffix}"


def weights_path(metadata_path: str | Path) -> Path:
    return _sibling(Path(metadata_path), ".safetensors")


def reference_path(metadata_path: str | Path) -> Path:
    return _sibling(Path(metadata_path), ".reference.safetensors")


def _write_atomically(path: Path, data: bytes) -> None:
    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".tmp", delete=False
    ) as file:
        temporary = Path(file.name)
        file.write(data)
    os.replace(temporary, path)


def _save_arrays(path: Path, arrays: dict) -> None:
    # safetensors needs contiguous arrays; ``require`` keeps scalars scalar.
    contiguous = {
        key: np.require(value, requirements="C") for key, value in arrays.items()
    }
    _write_atomically(path, safetensors.numpy.save(contiguous))


def _inference_state(model: nnx.Module) -> nnx.State:
    # Caches are rebuilt on load, and RNG streams are not needed for inference.
    return nnx.state(model, nnx.Not(nnx.Any(DerivedCache, nnx.RngState)))


def _named_variables(state: nnx.State) -> dict:
    return {
        "/".join(map(str, path)): variable
        for path, variable in nnx.to_flat_state(state)
    }


def rollout_function(model: nnx.Module, times: np.ndarray):
    """Compiled ``u0 -> model.inference(u0, times)`` for fixed times."""
    model.eval()
    graphdef, state = nnx.split(model)
    times = np.asarray(times, dtype=np.float32)

    def rollout(u0):
        restored = nnx.merge(graphdef, state, copy=True)
        # Some ``inference`` methods plan the rollout from the time values, which
        # must therefore stay concrete while the function is traced.
        with jax.ensure_compile_time_eval():
            return restored.inference(u0, times)

    return jax.jit(rollout)


def reference_input(spec: ProblemSpec) -> np.ndarray:
    """A fixed smooth periodic field on the training grid."""
    rng = np.random.default_rng(0)
    axes = [
        np.linspace(0.0, 2 * np.pi, n, endpoint=False)
        for n in spec.train_spatial_discretization
    ]
    grid = np.meshgrid(*axes, indexing="ij")
    shape = (REFERENCE_BATCH_SIZE, spec.train_channels)

    def field():
        values = np.zeros((*shape, *grid[0].shape))
        space = (None,) * len(grid)
        for mode in range(1, 4):
            for coordinate in grid:
                amplitude = rng.normal(size=shape) / mode
                phase = rng.uniform(0.0, 2 * np.pi, size=shape)
                values += amplitude[(..., *space)] * np.sin(
                    mode * coordinate + phase[(..., *space)]
                )
        return np.moveaxis(values, 1, -1)

    u0 = field()
    if spec.train_complex_valued:
        return (u0 + 1j * field()).astype(np.complex64)
    return u0.astype(np.float32)


def _relative_difference(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def save_model_export(
    model: nnx.Module,
    path: str | Path,
    *,
    problem: str,
    model_name: str,
    config: ConfigDict,
) -> Path:
    """Write the files for ``<path>`` and return the path of the JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = path.parent / f"{path.name}.json"
    spec = get_problem_spec(problem)
    dt = float(getattr(config.arch, "dt", None) or spec.train_dt)

    _save_arrays(
        weights_path(metadata_path),
        {
            key: np.asarray(variable.get_value())
            for key, variable in _named_variables(_inference_state(model)).items()
        },
    )
    u0 = reference_input(spec)
    times = dt * np.arange(1, REFERENCE_STEPS + 1, dtype=np.float32)
    expected = np.asarray(rollout_function(model, times)(u0))
    if not np.all(np.isfinite(expected)):
        raise ValueError("The reference prediction is not finite.")
    _save_arrays(
        reference_path(metadata_path),
        {"u0": u0, "times": times, "expected": expected},
    )
    # Written last, so its presence marks a complete export.
    write_json_atomically(
        metadata_path,
        {
            "format_version": FORMAT_VERSION,
            "problem": problem,
            "model": model_name,
            "dt": dt,
            "config": config_snapshot(config),
            **code_version(),
            "environment": {
                "python": platform.python_version(),
                "jax": jax.__version__,
                "flax": flax.__version__,
                "matmul_precision": jax.config.jax_default_matmul_precision,
                "device": jax.devices()[0].device_kind,
            },
        },
    )
    return metadata_path


def check_reference(
    model: nnx.Module,
    metadata_path: str | Path,
    *,
    tolerance: float = DEFAULT_TOLERANCE,
) -> float:
    """Recompute the saved reference predictions; return the relative error."""
    reference = safetensors.numpy.load_file(reference_path(metadata_path))
    actual = np.asarray(
        rollout_function(model, reference["times"])(reference["u0"])
    )
    difference = _relative_difference(actual, reference["expected"])
    # Written this way so that a non-finite difference also fails.
    if not difference <= tolerance:
        saved = json.loads(Path(metadata_path).read_text())
        raise ValueError(
            f"{metadata_path} does not reproduce its reference predictions: "
            f"relative difference {difference:.2e} exceeds {tolerance:.0e}. "
            f"It was saved at commit {saved.get('git_commit')} with "
            f"{saved.get('environment')}."
        )
    return difference


# Names in files saved before 2026-12-22.
_FORMER_MODEL_NAMES = {"igukno": "gukno"}
# Encoder options removed on 2026-12-22, with the value that switched them off
# (None: the option had no effect on its own).
_REMOVED_ENCODER_OPTIONS = {
    "block_type": "glow",
    "independent_decoder": False,
    "spline_bins": None,
    "spline_radius": None,
}


def _drop_removed_options(config: ConfigDict) -> None:
    """Remove inactive former options; refuse a model that used one."""
    options = config.arch.get("autoencoder_args")
    if not options:
        return
    for name, inactive in _REMOVED_ENCODER_OPTIONS.items():
        if name not in options:
            continue
        if inactive is not None and options[name] != inactive:
            raise ValueError(
                f"This model uses {name}={options[name]!r}, which was removed on "
                "2026-12-22. Load it with an earlier commit."
            )
        del options[name]


def load_model_export(
    metadata_path: str | Path,
    *,
    verify: bool = True,
    tolerance: float = DEFAULT_TOLERANCE,
) -> nnx.Module:
    """Rebuild a saved model in eval mode and check its reference predictions."""
    metadata_path = Path(metadata_path)
    metadata = json.loads(metadata_path.read_text())
    if metadata.get("format_version") != FORMAT_VERSION:
        raise ValueError(
            f"Unsupported model format: {metadata.get('format_version')!r}."
        )
    config = ConfigDict(metadata["config"])
    _drop_removed_options(config)
    model = get_model_factory(_FORMER_MODEL_NAMES.get(metadata["model"], metadata["model"]))(
        get_problem_spec(metadata["problem"]),
        config.arch,
        rngs=nnx.Rngs(params=config.seed, dropout=config.seed + 1),
    )
    state = _inference_state(model)
    variables = _named_variables(state)
    arrays = safetensors.numpy.load_file(weights_path(metadata_path))
    if set(arrays) != set(variables):
        different = sorted(set(arrays) ^ set(variables))
        raise ValueError(
            f"The weights do not match the rebuilt model; {len(different)} "
            f"entries differ, for example {different[0]}."
        )
    for key, variable in variables.items():
        value = arrays[key]
        if value.shape != np.shape(variable.get_value()):
            raise ValueError(f"Shape mismatch for {key}.")
        variable.set_value(jnp.asarray(value))
    nnx.update(model, state)
    for _, graph_node in nnx.iter_graph(model):
        refresh_cache = getattr(graph_node, "refresh_cache", None)
        if callable(refresh_cache):
            refresh_cache()
    model.eval()
    if verify:
        check_reference(model, metadata_path, tolerance=tolerance)
    return model


def export_rollout(
    metadata_path: str | Path,
    output: str | Path | None = None,
    *,
    num_steps: int,
    batch_size: int = 1,
    platforms: tuple[str, ...] = ("cpu", "cuda"),
    tolerance: float = DEFAULT_TOLERANCE,
) -> tuple[Path, float]:
    """Write a ``jax.export`` file predicting ``num_steps`` steps.

    The file maps ``u0`` of shape ``(batch_size, *space, channels)`` on the
    training grid to ``(batch_size, num_steps, *space, channels)``. All three
    sizes are fixed. Returns its path and its relative difference from the
    rebuilt model on the platform running this function.
    """
    if num_steps <= 0 or batch_size <= 0:
        raise ValueError("num_steps and batch_size must be positive.")
    current = "cuda" if jax.default_backend() == "gpu" else jax.default_backend()
    if current not in platforms:
        raise ValueError(
            f"The export is checked by running it, so platforms {platforms} "
            f"must include the current one, '{current}'."
        )
    metadata_path = Path(metadata_path)
    output = (
        _sibling(metadata_path, ".jaxexport") if output is None else Path(output)
    )
    metadata = json.loads(metadata_path.read_text())
    model = load_model_export(metadata_path, tolerance=tolerance)
    times = metadata["dt"] * np.arange(1, num_steps + 1, dtype=np.float32)
    rollout = rollout_function(model, times)

    u0 = safetensors.numpy.load_file(reference_path(metadata_path))["u0"]
    u0 = np.resize(u0, (batch_size, *u0.shape[1:]))
    signature = jax.ShapeDtypeStruct(u0.shape, u0.dtype)
    serialized = export.export(rollout, platforms=list(platforms))(
        signature
    ).serialize()

    exported = export.deserialize(serialized)
    difference = _relative_difference(
        np.asarray(exported.call(u0)), np.asarray(rollout(u0))
    )
    if not difference <= tolerance:
        raise ValueError(
            f"The exported rollout differs from the model by {difference:.2e}."
        )
    _write_atomically(output, bytes(serialized))
    return output, difference
