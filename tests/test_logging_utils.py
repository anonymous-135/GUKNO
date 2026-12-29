from __future__ import annotations

from io import StringIO
import logging
import unittest

from rich.console import Console
from rich.logging import RichHandler

from gukno.utils.logging_utils import _AnsiColorFormatter


class AnsiColorFormatterTest(unittest.TestCase):
    def test_rich_exception_second_format_pass_has_prefix(self):
        stream = StringIO()
        handler = RichHandler(
            console=Console(file=stream, force_terminal=False),
            show_path=False,
            show_time=False,
            markup=False,
            rich_tracebacks=True,
        )
        handler.setFormatter(_AnsiColorFormatter(use_color=False))
        logger = logging.Logger("gukno.tests.logging")
        logger.addHandler(handler)

        try:
            raise RuntimeError("checkpoint failed")
        except RuntimeError:
            logger.exception("Orbax background save failed")

        output = stream.getvalue()
        self.assertIn("GUKNO: gukno.tests.logging", output)
        self.assertIn("Orbax background save failed", output)
        self.assertIn("RuntimeError: checkpoint failed", output)


if __name__ == "__main__":
    unittest.main()
