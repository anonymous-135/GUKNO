from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import petname

# Order matters: longer names first to avoid partial prefix matches.
NETWORK_PREFIXES = (
    "pdetransformer",
    "gukno_function",
    "gukno_combined",
    "gukno_vector",
    "fno_continuous",
    "fno_stepper",
    "igukno",
    "gukno2",
    "gukno",
    "hnko",
    "eno",
)


def parse_model_id(model_id: str) -> tuple[str, str, str]:
    """Parse model id format: <network>_<problem>_<run_name>."""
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
    return Path(project_root) / "models" / f"{model_id}.pkl"
