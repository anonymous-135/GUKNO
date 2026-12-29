"""Neural-network modules used by GUKNO."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING


_EXPORTS = {
    "AutoEncoder": ("gukno.networks.autoencoders", "AutoEncoder"),
    "FNO": ("gukno.networks.backbones", "FNO"),
    "GUKNO": ("gukno.networks.gukno", "GUKNO"),
    "MLP": ("gukno.networks.backbones", "MLP"),
    "PositionalEncoding": (
        "gukno.networks.positional_encoding",
        "PositionalEncoding",
    ),
    "Siren": ("gukno.networks.backbones", "Siren"),
}

if TYPE_CHECKING:
    from .autoencoders import AutoEncoder
    from .backbones import FNO, MLP, Siren
    from .gukno import GUKNO
    from .positional_encoding import PositionalEncoding


def __getattr__(name: str):
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from exc
    return getattr(import_module(module_name), attribute)


__all__ = sorted(_EXPORTS)
