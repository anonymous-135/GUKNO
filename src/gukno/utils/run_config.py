"""Record the configuration of a run and guard resumption against changes."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

logger = logging.getLogger(__name__)

RUN_CONFIG_NAME = "run_config.json"
# A resumed run must keep these. Everything else may change, as the curriculum
# does between stages (horizon, loss weights, target step, selection metric).
FIXED_ON_RESUME = ("arch", "optim", "seed", "dataloader.batch_size")


def config_snapshot(config: Any) -> dict:
    """The configuration as plain JSON types."""
    return json.loads(json.dumps(config.to_dict(), default=str))


def code_version() -> dict:
    """Git commit of the source tree, if it is a checkout."""

    def git(*args):
        return subprocess.run(
            ["git", *args],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()

    try:
        return {
            "git_commit": git("rev-parse", "HEAD"),
            "uncommitted_changes": bool(
                git("status", "--porcelain", "--untracked-files=no")
            ),
        }
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "uncommitted_changes": None}


def write_json_atomically(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, suffix=".tmp", delete=False
        ) as file:
            temporary = Path(file.name)
            json.dump(payload, file, indent=2, sort_keys=True)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if not isinstance(value, dict):
        return {prefix: value}
    flat: dict[str, Any] = {}
    for key, item in value.items():
        flat.update(_flatten(item, f"{prefix}.{key}" if prefix else key))
    return flat


# Settings added after runs were started, with the value that reproduces the
# behavior from before they existed. A saved run without the key resumes if the
# current value is this one.
ADDED_SETTING_DEFAULTS = {
    "optim.cosine_restart_warmup_steps": 0,
    "optim.cosine_cycle_decay": 1.0,
    "optim.cosine_continuous": False,
}


def _added_with_old_behavior(key: str, saved: dict, current: dict) -> bool:
    return (
        key not in saved
        and key in ADDED_SETTING_DEFAULTS
        and current.get(key) == ADDED_SETTING_DEFAULTS[key]
    )


def check_resume_config(run_dir: Path, config: Any) -> None:
    """Raise if a setting that must stay fixed differs from the saved run."""
    path = Path(run_dir) / RUN_CONFIG_NAME
    if not path.is_file():
        logger.warning(
            "%s has no %s, so the configuration cannot be compared.",
            run_dir,
            RUN_CONFIG_NAME,
        )
        return
    saved = _flatten(json.loads(path.read_text())["config"])
    current = _flatten(config_snapshot(config))
    changed = sorted(
        key
        for key in saved.keys() | current.keys()
        if (saved.get(key) != current.get(key) or (key in saved) != (key in current))
        and not _added_with_old_behavior(key, saved, current)
    )
    fixed = [
        key
        for key in changed
        if any(key == name or key.startswith(f"{name}.") for name in FIXED_ON_RESUME)
    ]
    if fixed:
        details = "; ".join(
            f"{key}: {saved.get(key)!r} -> {current.get(key)!r}" for key in fixed
        )
        raise ValueError(
            f"Refusing to resume {run_dir} with changed settings ({details}). "
            "Use a new --run_name, or restore the original settings."
        )
    if changed:
        logger.info("Resuming with changed settings: %s", ", ".join(changed))


def write_run_config(run_dir: Path, config: Any) -> None:
    write_json_atomically(
        Path(run_dir) / RUN_CONFIG_NAME,
        {"config": config_snapshot(config), **code_version()},
    )
