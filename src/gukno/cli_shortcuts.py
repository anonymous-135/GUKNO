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
    "unet_stepper",
    "hnko",
    "kno",
    "gukno",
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


def _has_option(args: list[str], name: str) -> bool:
    return any(argument == name or argument.startswith(f"{name}=") for argument in args)


def _pop_option(args: list[str], name: str) -> str | None:
    for index, argument in enumerate(args):
        if argument.startswith(f"{name}="):
            args.pop(index)
            return argument.partition("=")[2]
        if argument == name:
            if index + 1 >= len(args):
                raise ValueError(f"{name} requires a value.")
            args.pop(index)
            return args.pop(index)
    return None


def _maybe_run_default_curriculum(
    problem: str,
    model: str,
    extra: list[str],
) -> int | None:
    """Dispatch the canonical KdV/NLS/ZK GUKNO command before importing JAX."""
    if problem not in {"kdv", "nls", "zk"} or model != "gukno":
        return None

    single_stage = "--single-stage" in extra
    if single_stage:
        extra.remove("--single-stage")
    bypass = bool(
        single_stage
        or _has_option(extra, "--config")
        or "--dry_run" in extra
        or "--count_params" in extra
        or "--help" in extra
        or "-h" in extra
    )
    if bypass:
        return None

    from gukno.training.default_curriculum import (
        CurriculumRequest,
        default_budget,
        run_default_curriculum,
    )

    try:
        seeds_count_value = _pop_option(extra, "--seeds")
        seed_value = _pop_option(extra, "--seed")
        if seeds_count_value is not None and seed_value is not None:
            raise ValueError("Use either --seed or --seeds, not both.")
        if seeds_count_value is not None:
            seeds_count = int(seeds_count_value)
            if seeds_count <= 0:
                raise ValueError("--seeds must be a positive count.")
            seeds = tuple(range(seeds_count))
        else:
            seed = 0 if seed_value is None else int(seed_value)
            if seed < 0:
                raise ValueError("--seed must be non-negative.")
            seeds = (seed,)

        gpus_value = _pop_option(extra, "--gpus")
        gpu_value = _pop_option(extra, "--gpu")
        if gpus_value is not None and gpu_value is not None:
            raise ValueError("Use either --gpu or --gpus, not both.")
        gpu_spec = gpus_value or gpu_value or "0"
        gpus = tuple(item.strip() for item in gpu_spec.split(",") if item.strip())
        if not gpus:
            raise ValueError("--gpus must contain at least one GPU identifier.")

        num_steps_value = _pop_option(extra, "--num_steps")
        default_steps, default_horizon = default_budget(problem)
        num_steps = default_steps if num_steps_value is None else int(num_steps_value)
        run_name = _pop_option(extra, "--run_name")
        block_value = _pop_option(extra, "--rollout_block")
        rollout_block = 4 if block_value is None else int(block_value)
        if rollout_block <= 0 or 8 % rollout_block:
            raise ValueError("--rollout_block must divide 8 (every stage horizon).")
        horizon_value = _pop_option(extra, "--max_horizon")
        per_run_value = _pop_option(extra, "--gpus_per_run")
        blocks_value = _pop_option(extra, "--gradient_blocks")
        gradient_blocks = (
            None if blocks_value is None
            else tuple(int(item) for item in blocks_value.split(","))
        )
        request = CurriculumRequest(
            problem=problem,
            seeds=seeds,
            gpus=gpus,
            num_steps=num_steps,
            run_name=run_name,
            extra_args=tuple(extra),
            rollout_block=rollout_block,
            # ZK stops at horizon 16 unless --max_horizon says otherwise.
            max_horizon=default_horizon if horizon_value is None else int(horizon_value),
            gradient_blocks=gradient_blocks,
            gpus_per_run=1 if per_run_value is None else int(per_run_value),
            project_root=_project_root(),
        )
        return run_default_curriculum(request)
    except ValueError as exc:
        logger.error("%s", exc)
        return 2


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

    curriculum_result = _maybe_run_default_curriculum(problem, model, extra)
    if curriculum_result is not None:
        return curriculum_result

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

    curriculum_result = _maybe_run_default_curriculum(problem, model, extra)
    if curriculum_result is not None:
        return curriculum_result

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


def kno_main() -> int:
    return _run_model("kno")


def eno_main() -> int:
    return _run_model("eno")


def gukno_main() -> int:
    return _run_model("gukno")


def pdetransformer_main() -> int:
    return _run_model("pdetransformer")
