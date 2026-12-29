from __future__ import annotations

import argparse
import os
from collections.abc import MutableMapping, Sequence


CUDA_VISIBLE_DEVICES_ENV = "CUDA_VISIBLE_DEVICES"


def non_negative_int(value: str) -> int:
    """Parse a non-negative integer for a command-line argument."""
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("expected a non-negative integer")
    return parsed


def select_gpu_from_argv(
    argv: Sequence[str],
    environment: MutableMapping[str, str] | None = None,
) -> int | None:
    """Apply ``--gpu`` before JAX, Torch, or Lightning enumerate devices."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--gpu", type=non_negative_int)
    args, _ = parser.parse_known_args(argv)

    if args.gpu is not None:
        target = os.environ if environment is None else environment
        target[CUDA_VISIBLE_DEVICES_ENV] = str(args.gpu)
    return args.gpu
