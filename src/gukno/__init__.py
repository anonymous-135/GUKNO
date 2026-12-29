"""
The GUKNO package provides a model for working with measure-preserving PDEs in all spatial dimensions.

"""

import logging
import os
import sys
from typing import TYPE_CHECKING


logging.getLogger(__name__).addHandler(logging.NullHandler())


def _use_full_matmul_precision() -> None:
	"""Multiply float32 and complex64 matrices at full precision.

	Some GPUs otherwise use a much less precise format, with errors near 1e-3,
	which breaks the exact inverse and unitarity that the models rely on. Set
	``JAX_DEFAULT_MATMUL_PRECISION`` to choose another precision.
	"""
	precision = os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")
	# JAX reads the variable on import. Importing it here instead would be too
	# early for scripts that still have to select a GPU.
	jax = sys.modules.get("jax")
	if jax is not None and jax.config.jax_default_matmul_precision is None:
		jax.config.update("jax_default_matmul_precision", precision)


_use_full_matmul_precision()

if TYPE_CHECKING:
	from .networks.gukno import GUKNO as GUKNO


def __getattr__(name: str):
	if name == "GUKNO":
		from .networks.gukno import GUKNO as _GUKNO
		return _GUKNO
	raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["GUKNO"]

__version__ = "0.1.0"
