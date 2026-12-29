from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import petname

# Order matters: longer names first to avoid partial prefix matches.
NETWORK_PREFIXES = (
    "pdetransformer",
    "fno_continuous",
    "unet_stepper",
    "fno_stepper",
    "gukno",
    "hnko",
    "kno",
    "eno",
)

# Models saved before 2026-12-22 have the model's old name in their file names.
_OLD_GUKNO, _GUKNO = "igukno_", "gukno_"


def _with_old_name(name: str) -> str | None:
    return _OLD_GUKNO + name[len(_GUKNO):] if name.startswith(_GUKNO) else None


def parse_model_id(model_id: str) -> tuple[str, str, str]:
    """Parse model id format: <network>_<problem>_<run_name>."""
    if model_id.startswith(_OLD_GUKNO):
        model_id = _GUKNO + model_id[len(_OLD_GUKNO):]
    for network in NETWORK_PREFIXES:
        prefix = f"{network}_"
        if not model_id.startswith(prefix):
            continue

        rest = model_id[len(prefix):]
        if "_" not in rest:
            break

        problem, run_name = rest.split("_", 1)
        if problem and run_name:
            return network, problem, run_name
        break

    expected = "<network>_<problem>_<run_name>"
    supported = ", ".join(NETWORK_PREFIXES)
    raise ValueError(
        f"Invalid model id '{model_id}'. Expected {expected} with network in [{supported}]"
    )


def build_model_id(network: str, problem: str, run_name: str) -> str:
    return f"{network}_{problem}_{run_name}"


def _default_run_suffix() -> str:
    timestamp = datetime.now(ZoneInfo("Europe/Oslo")).strftime("%d.%m-%H.%M")
    return f"{petname.Generate(2, separator='-')}-{timestamp}"


def normalize_run_name(network: str, problem: str, run_name: str | None) -> str:
    prefix = f"{network}_{problem}_"
    if not run_name:
        return f"{prefix}{_default_run_suffix()}"
    if run_name.startswith(prefix):
        return run_name
    return f"{prefix}{run_name}"


def model_path_from_id(project_root: str | Path, model_id: str) -> Path:
    """The portable files of a model if present, otherwise its pickle."""
    models = Path(project_root) / "models"
    for name in (model_id, _with_old_name(model_id)):
        if name is None:
            continue
        metadata = models / f"{name}.json"
        if metadata.is_file() and (models / f"{name}.safetensors").is_file():
            return metadata
        if (models / f"{name}.pkl").is_file():
            return models / f"{name}.pkl"
    return models / f"{model_id}.pkl"


def saved_model_ids(project_root: str | Path, pattern: str) -> list[str]:
    """Ids matching ``pattern`` that are saved in either format."""
    models = Path(project_root) / "models"
    patterns = [p for p in (pattern, _with_old_name(pattern)) if p is not None]
    pickles = {path.stem for p in patterns for path in models.glob(f"{p}.pkl")}
    portable = {
        path.stem
        for p in patterns
        for path in models.glob(f"{p}.json")
        if path.with_suffix(".safetensors").is_file()
    }
    return sorted(pickles | portable)
