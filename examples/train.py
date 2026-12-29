from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _problem_from_argv(argv: list[str]) -> str | None:
    """Read ``--problem`` without importing the JAX training stack."""
    for index, argument in enumerate(argv):
        if argument == "--problem":
            return argv[index + 1] if index + 1 < len(argv) else None
        if argument.startswith("--problem="):
            return argument.partition("=")[2] or None
    return None


def main(argv=None):
    # XLA reads its allocator settings when the GPU backend is initialized.
    # ``examples.utils.training`` imports JAX at module scope, so configure the
    # problem-specific default before importing that module. Explicit shell or
    # queue-worker settings remain authoritative.
    effective_argv = list(sys.argv[1:] if argv is None else argv)
    from gukno.utils.device_selection import select_gpu_from_argv
    from gukno.utils.xla_memory import set_default_xla_memory_fraction

    select_gpu_from_argv(effective_argv)
    problem = _problem_from_argv(effective_argv)
    if problem is not None:
        set_default_xla_memory_fraction(problem)

    from examples.utils.training import run_training

    return run_training(effective_argv)


if __name__ == "__main__":
    main()
