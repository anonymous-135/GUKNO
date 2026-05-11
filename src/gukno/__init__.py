"""
The GUKNO package provides a model for working with measure-preserving PDEs in all spatial dimensions.

"""

import logging
from typing import TYPE_CHECKING


logging.getLogger(__name__).addHandler(logging.NullHandler())

if TYPE_CHECKING:
	from .networks.gukno import GUKNO as GUKNO
	from .networks.igukno import iGUKNO as iGUKNO


def __getattr__(name: str):
	if name == "GUKNO":
		from .networks.gukno import GUKNO as _GUKNO
		return _GUKNO
	if name == "iGUKNO":
		from .networks.igukno import iGUKNO as _iGUKNO
		return _iGUKNO
	raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = ["GUKNO", "iGUKNO"]

__version__ = "0.1.0"
