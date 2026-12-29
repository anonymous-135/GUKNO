from __future__ import annotations

import logging
import os
import sys

from rich.console import Console
from rich.logging import RichHandler

from gukno.utils.run_summary import configure_run_summary_logging


_CONSOLE: Console | None = None


def get_console() -> Console:
    """Return the shared console used by logs and Rich progress."""
    global _CONSOLE
    if _CONSOLE is None:
        _CONSOLE = Console(stderr=True)
    return _CONSOLE


def _configure_third_party_loggers() -> None:
    """Reduce noisy dependency logging in CLI training runs."""
    # Orbax emits many checkpoint progress lines via the absl logger.
    logging.getLogger("absl").setLevel(logging.WARNING)
    logging.getLogger("jax").setLevel(logging.WARNING)
    logging.getLogger("jax._src.xla_bridge").setLevel(logging.WARNING)
    logging.getLogger("orbax").setLevel(logging.WARNING)

    # If absl is installed, align its internal verbosity with Python logging.
    try:
        from absl import logging as absl_logging  # type: ignore

        absl_logging.set_verbosity(absl_logging.WARNING)
        absl_logging.set_stderrthreshold("warning")
    except Exception:
        # Keep logging setup resilient even if absl internals change.
        pass


class _AnsiColorFormatter(logging.Formatter):
    """Small ANSI formatter for human-friendly CLI logs."""

    _RESET = "\033[0m"
    _LABEL = "GUKNO:"
    _LABEL_COLOR = "\033[1;36m"  # light blue
    _COLORS = {
        logging.DEBUG: "\033[36m",      # cyan
        logging.INFO: "\033[32m",       # green
        logging.WARNING: "\033[33m",    # yellow
        logging.ERROR: "\033[31m",      # red
        logging.CRITICAL: "\033[35m",   # magenta
    }

    def __init__(self, *, use_color: bool):
        super().__init__(fmt="%(prefix)s %(name)s: %(message)s")
        self._use_color = use_color

    def formatMessage(self, record: logging.LogRecord) -> str:
        """Format one pass, including Rich's direct exception reformat.

        ``RichHandler.emit`` first calls ``Formatter.format`` and then, for
        records with ``exc_info``, calls ``Formatter.formatMessage`` directly.
        Injecting the custom field here covers both passes.
        """
        had_prefix = hasattr(record, "prefix")
        original_prefix = getattr(record, "prefix", None)

        prefix = self._LABEL
        if self._use_color:
            prefix = f"{self._LABEL_COLOR}{self._LABEL}{self._RESET}"

        record.prefix = prefix
        try:
            return super().formatMessage(record)
        finally:
            if had_prefix:
                record.prefix = original_prefix
            else:
                delattr(record, "prefix")


def _should_use_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    force_color = os.environ.get("FORCE_COLOR")
    if force_color and force_color != "0":
        return True
    return sys.stderr.isatty()


def configure_logging(level: str = "INFO") -> None:
    """Configure root logging once for gukno CLI runs."""
    root_logger = logging.getLogger()
    _configure_third_party_loggers()
    configure_run_summary_logging()

    if any(getattr(handler, "_gukno_handler", False) for handler in root_logger.handlers):
        root_logger.setLevel(level.upper())
        return

    handler = RichHandler(
        console=get_console(),
        show_path=False,
        show_time=False,
        markup=False,
        rich_tracebacks=True,
    )
    handler._gukno_handler = True  # type: ignore[attr-defined]
    handler.setFormatter(_AnsiColorFormatter(use_color=False))

    root_logger.addHandler(handler)
    root_logger.setLevel(level.upper())
