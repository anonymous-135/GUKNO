from __future__ import annotations

from collections.abc import MutableMapping
import os


XLA_MEMORY_FRACTION_ENV = "XLA_PYTHON_CLIENT_MEM_FRACTION"

# Final-stage synchronized stress tests (including the widest gradient window
# and the step-100 Stiefel projection) were run with this allocation. KdV and
# NLS use batch 32 directly; ZK uses batch 8 with four-way accumulation.
# Explicit user-provided environment values remain authoritative.
_DEFAULT_MEMORY_FRACTIONS = {
    "kdv": "0.90",
    "nls": "0.90",
    "zk": "0.90",
}


def set_default_xla_memory_fraction(
    problem: str,
    environ: MutableMapping[str, str] | None = None,
) -> str | None:
    """Set the measured per-problem XLA memory default, if one is known.

    Existing environment values are preserved. This function intentionally
    has no JAX dependency so callers can use it before importing JAX.
    Problems without a measured default leave the environment untouched.
    """
    environment = os.environ if environ is None else environ
    default = _DEFAULT_MEMORY_FRACTIONS.get(problem)
    if default is None:
        return environment.get(XLA_MEMORY_FRACTION_ENV)
    return environment.setdefault(XLA_MEMORY_FRACTION_ENV, default)
