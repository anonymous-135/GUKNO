from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
from threading import Lock
import traceback
from typing import Any, Mapping, Sequence


RUN_SUMMARY_PATH_ENV = "GUKNO_RUN_SUMMARY_PATH"

_WRITE_LOCK = Lock()
_EXCEPTION_HOOK_INSTALLED = False


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_path(path: str | Path | None = None) -> Path | None:
    value = path if path is not None else os.environ.get(RUN_SUMMARY_PATH_ENV)
    if not value:
        return None
    return Path(value).expanduser().resolve()


def _write_event(
    event: str,
    *,
    path: str | Path | None = None,
    mode: str = "a",
    **fields: Any,
) -> None:
    summary_path = _resolve_path(path)
    if summary_path is None:
        return
    record = {
        "event": event,
        "timestamp": _utc_now(),
        **fields,
    }
    line = json.dumps(record, default=str, sort_keys=True)
    with _WRITE_LOCK:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open(mode, encoding="utf-8") as summary_file:
            summary_file.write(line)
            summary_file.write("\n")


def append_run_summary(
    event: str,
    *,
    path: str | Path | None = None,
    **fields: Any,
) -> None:
    """Append one compact, machine-readable event to the active run log.

    The helper is deliberately a no-op when ``GUKNO_RUN_SUMMARY_PATH`` is not
    set, so ordinary interactive training does not create an extra artifact.
    """
    _write_event(event, path=path, **fields)


class _RunSummaryWarningHandler(logging.Handler):
    """Copy warnings and errors to the compact run log, never INFO progress."""

    _gukno_run_summary_handler = True

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)

    def emit(self, record: logging.LogRecord) -> None:
        if _resolve_path() is None:
            return
        fields: dict[str, Any] = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            fields["traceback"] = "".join(
                traceback.format_exception(*record.exc_info)
            )
        try:
            append_run_summary("log_message", **fields)
        except Exception:
            # A logging handler must not mask the original warning or failure.
            pass


def configure_run_summary_logging() -> None:
    """Install compact warning/error and uncaught-exception capture once."""
    global _EXCEPTION_HOOK_INSTALLED

    if _resolve_path() is None:
        return

    root_logger = logging.getLogger()
    if not any(
        getattr(handler, "_gukno_run_summary_handler", False)
        for handler in root_logger.handlers
    ):
        root_logger.addHandler(_RunSummaryWarningHandler())
    logging.captureWarnings(True)

    if _EXCEPTION_HOOK_INSTALLED:
        return
    previous_hook = sys.excepthook

    def _summary_exception_hook(exc_type, exc_value, exc_traceback):
        try:
            append_run_summary(
                "unhandled_exception",
                exception_type=exc_type.__name__,
                message=str(exc_value),
                traceback="".join(
                    traceback.format_exception(
                        exc_type,
                        exc_value,
                        exc_traceback,
                    )
                ),
            )
        finally:
            previous_hook(exc_type, exc_value, exc_traceback)

    sys.excepthook = _summary_exception_hook
    _EXCEPTION_HOOK_INSTALLED = True


def _with_rich_progress(command: Sequence[str]) -> list[str]:
    command = list(command)
    option = "--progress_bar.type"
    if not any(
        argument == option or argument.startswith(f"{option}=")
        for argument in command
    ):
        command.extend((option, "rich"))
    return command


def run_logged_subprocess(
    command: Sequence[str],
    *,
    env: Mapping[str, str],
    log_path: str | Path,
    run_name: str,
    gpu: int,
) -> subprocess.CompletedProcess:
    """Run queued training visibly while writing only a compact run summary.

    Standard output and error are intentionally inherited. This preserves the
    child's TTY, allowing Rich to update progress in the launching terminal
    without serializing every refresh to disk. W&B console capture is disabled
    for the child only; metric, config, media, and summary logging are
    unaffected.
    """
    effective_command = _with_rich_progress(command)
    summary_path = _resolve_path(log_path)
    assert summary_path is not None

    child_env = dict(env)
    child_env[RUN_SUMMARY_PATH_ENV] = str(summary_path)
    child_env["WANDB_CONSOLE"] = "off"

    _write_event(
        "run_started",
        path=summary_path,
        mode="w",
        run_name=run_name,
        gpu=gpu,
        host=socket.gethostname(),
        launcher_pid=os.getpid(),
        command=effective_command,
    )
    try:
        # Do not pass stdout/stderr: the child must retain the terminal TTY.
        result = subprocess.run(
            effective_command,
            check=False,
            env=child_env,
        )
    except BaseException as exc:
        append_run_summary(
            "run_finished",
            path=summary_path,
            run_name=run_name,
            status=("interrupted" if isinstance(exc, KeyboardInterrupt) else "launcher_error"),
            exception_type=type(exc).__name__,
            message=str(exc),
        )
        raise

    append_run_summary(
        "run_finished",
        path=summary_path,
        run_name=run_name,
        status="completed" if result.returncode == 0 else "failed",
        returncode=result.returncode,
    )
    return result
