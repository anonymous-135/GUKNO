"""
Shared training utilities for gukno experiments.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from .loop import train_experiment as train_experiment


def __getattr__(name: str):
    if name == "train_experiment":
        from .loop import train_experiment as _train_experiment

        return _train_experiment
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["train_experiment"]
