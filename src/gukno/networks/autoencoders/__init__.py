"""Autoencoder Adapters for latent-dynamics models."""

from __future__ import annotations

from importlib import import_module


_EXPORTS = {
    "AutoEncoder": ("gukno.networks.autoencoders.base", "AutoEncoder"),
    "GlowAutoencoder": (
        "gukno.networks.autoencoders.glow",
        "GlowAutoencoder",
    ),
    "FNOAutoencoder": (
        "gukno.networks.autoencoders.fno_autoencoder",
        "FNOAutoencoder",
    ),
}


def __getattr__(name: str):
    try:
        module_name, attribute = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from exc
    return getattr(import_module(module_name), attribute)


__all__ = sorted(_EXPORTS)
