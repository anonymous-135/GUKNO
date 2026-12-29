from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from gukno.utils.run_summary import (
    RUN_SUMMARY_PATH_ENV,
    append_run_summary,
    configure_run_summary_logging,
    run_logged_subprocess,
)


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


class RunSummaryTest(unittest.TestCase):
    def test_queued_subprocess_keeps_terminal_and_writes_compact_status(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            log_path = Path(temporary_directory) / "trial.log"
            with patch(
                "gukno.utils.run_summary.subprocess.run",
                return_value=SimpleNamespace(returncode=0),
            ) as run:
                result = run_logged_subprocess(
                    ["uv", "run", "kdv", "gukno"],
                    env={"EXISTING": "value"},
                    log_path=log_path,
                    run_name="trial",
                    gpu=2,
                )

            self.assertEqual(result.returncode, 0)
            _, kwargs = run.call_args
            self.assertNotIn("stdout", kwargs)
            self.assertNotIn("stderr", kwargs)
            self.assertEqual(kwargs["env"]["WANDB_CONSOLE"], "off")
            self.assertEqual(
                kwargs["env"][RUN_SUMMARY_PATH_ENV],
                str(log_path.resolve()),
            )
            self.assertEqual(
                run.call_args.args[0][-2:],
                ["--progress_bar.type", "rich"],
            )

            records = _records(log_path)
            self.assertEqual(
                [record["event"] for record in records],
                ["run_started", "run_finished"],
            )
            self.assertEqual(records[0]["gpu"], 2)
            self.assertEqual(records[1]["status"], "completed")
            self.assertEqual(records[1]["returncode"], 0)

    def test_failed_subprocess_records_failure(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            log_path = Path(temporary_directory) / "failed.log"
            with patch(
                "gukno.utils.run_summary.subprocess.run",
                return_value=SimpleNamespace(returncode=7),
            ):
                run_logged_subprocess(
                    ["uv", "run", "nls", "gukno"],
                    env={},
                    log_path=log_path,
                    run_name="failed",
                    gpu=0,
                )

            finished = _records(log_path)[-1]
            self.assertEqual(finished["status"], "failed")
            self.assertEqual(finished["returncode"], 7)

    def test_explicit_progress_type_is_not_overridden(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            log_path = Path(temporary_directory) / "explicit.log"
            command = [
                "uv",
                "run",
                "kdv",
                "gukno",
                "--progress_bar.type",
                "tqdm",
            ]
            with patch(
                "gukno.utils.run_summary.subprocess.run",
                return_value=SimpleNamespace(returncode=0),
            ) as run:
                run_logged_subprocess(
                    command,
                    env={},
                    log_path=log_path,
                    run_name="explicit",
                    gpu=0,
                )

            self.assertEqual(run.call_args.args[0], command)

    def test_summary_logging_captures_warning_but_not_info(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            log_path = Path(temporary_directory) / "warnings.log"
            append_run_summary("run_started", path=log_path, run_name="warning")
            with patch.dict(
                os.environ,
                {RUN_SUMMARY_PATH_ENV: str(log_path)},
            ):
                configure_run_summary_logging()
                logger = logging.getLogger("gukno.tests.run_summary")
                logger.info("ordinary training progress")
                logger.warning("relevant warning")

            records = _records(log_path)
            messages = [
                record["message"]
                for record in records
                if record["event"] == "log_message"
            ]
            self.assertEqual(messages, ["relevant warning"])


if __name__ == "__main__":
    unittest.main()
