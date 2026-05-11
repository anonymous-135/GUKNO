from __future__ import annotations

import runpy
import sys
import os
from pathlib import Path
import logging

from gukno.utils.logging_utils import configure_logging


_SUPPORTED_MODELS = {
    "eno",
    "fno_stepper",
    "hnko",
    "gukno",
    "gukno_function",
    "gukno_vector",
    "gukno_combined",
    "igukno",
    "gukno2",
    "pdetransformer",
}

_SUPPORTED_PROBLEMS = {
    "ce",
    "kdv",
    "nls",
    "sw",
    "zk",
}

_PDETRANSFORMER_PROBLEMS = {
    "ce",
    "sw",
    "zk",
}

logger = logging.getLogger(__name__)

_RESULTS_COMMANDS = {"table", "plot-error", "plot-pred"}

def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _run_problem(problem: str, argv: list[str] | None = None) -> int:
    configure_logging(level=os.getenv("MPKNO_LOG_LEVEL", "INFO"))
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        logger.error("Usage: uv run %s <model> [extra train.py args]", problem)
        logger.info("Supported models: %s", ", ".join(sorted(_SUPPORTED_MODELS | {"results"})))
        return 2

    model, *extra = args
    if model == "results":
        results_script = _project_root() / "examples" / "problem_results.py"
        results_args = list(extra)
        # default to table if no result-type provided
        if not results_args or results_args[0] not in _RESULTS_COMMANDS:
            results_args = ["--problem", problem, *results_args]
        else:
            # insert --problem before any result-type-specific args
            results_args = ["--problem", problem, *results_args]

        sys.argv = [str(results_script), *results_args]
        runpy.run_path(str(results_script), run_name="__main__")
        return 0

    if model not in _SUPPORTED_MODELS:
        logger.error("Unsupported model '%s' for problem '%s'.", model, problem)
        logger.info("Supported models: %s", ", ".join(sorted(_SUPPORTED_MODELS | {"results"})))
        return 2

    if model == "pdetransformer":
        if problem not in _PDETRANSFORMER_PROBLEMS:
            logger.error("PDETransformer is not configured for problem '%s'.", problem)
            logger.info("Supported PDETransformer problems: %s", ", ".join(sorted(_PDETRANSFORMER_PROBLEMS)))
            return 2

        train_script = _project_root() / "baselines" / "pde-transformer.py"
        sys.argv = [str(train_script), "--dataset", problem, *extra]
        runpy.run_path(str(train_script), run_name="__main__")
        return 0

    train_script = _project_root() / "examples" / "train.py"
    sys.argv = [str(train_script), "--problem", problem, "--model", model, *extra]
    runpy.run_path(str(train_script), run_name="__main__")
    return 0


def _run_model(model: str, argv: list[str] | None = None) -> int:
    configure_logging(level=os.getenv("MPKNO_LOG_LEVEL", "INFO"))
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        logger.error("Usage: uv run %s <problem> [extra train.py args]", model)
        logger.info("Supported problems: %s", ", ".join(sorted(_SUPPORTED_PROBLEMS)))
        return 2

    problem, *extra = args
    if problem not in _SUPPORTED_PROBLEMS:
        logger.error("Unsupported problem '%s' for model '%s'.", problem, model)
        logger.info("Supported problems: %s", ", ".join(sorted(_SUPPORTED_PROBLEMS)))
        return 2

    if model == "pdetransformer":
        if problem not in _PDETRANSFORMER_PROBLEMS:
            logger.error("PDETransformer is not configured for problem '%s'.", problem)
            logger.info("Supported PDETransformer problems: %s", ", ".join(sorted(_PDETRANSFORMER_PROBLEMS)))
            return 2

        train_script = _project_root() / "baselines" / "pde-transformer.py"
        sys.argv = [str(train_script), "--dataset", problem, *extra]
        runpy.run_path(str(train_script), run_name="__main__")
        return 0

    train_script = _project_root() / "examples" / "train.py"
    sys.argv = [str(train_script), "--problem", problem, "--model", model, *extra]
    runpy.run_path(str(train_script), run_name="__main__")
    return 0


def ce_main() -> int:
    return _run_problem("ce")


def kdv_main() -> int:
    return _run_problem("kdv")


def nls_main() -> int:
    return _run_problem("nls")


def sw_main() -> int:
    return _run_problem("sw")


def zk_main() -> int:
    return _run_problem("zk")


def fno_stepper_main() -> int:
    return _run_model("fno_stepper")


def hnko_main() -> int:
    return _run_model("hnko")


def eno_main() -> int:
    return _run_model("eno")


def gukno_main() -> int:
    return _run_model("gukno")


def igukno_main() -> int:
    return _run_model("igukno")


def gukno2_main() -> int:
    return _run_model("gukno2")


def pdetransformer_main() -> int:
    return _run_model("pdetransformer")
