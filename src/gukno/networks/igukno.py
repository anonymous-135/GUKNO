from __future__ import annotations

from gukno.networks.gukno import GUKNO


class iGUKNO(GUKNO):
    """GUKNO variant using a Glow autoencoder Adapter."""

    def __init__(self, *args, latent_state="function", autoencoder_type="glow", **kwargs):
        if latent_state != "function":
            raise ValueError("iGUKNO currently supports only the function latent state.")
        if autoencoder_type != "glow":
            raise ValueError("iGUKNO always uses the Glow autoencoder Adapter.")
        super().__init__(
            *args,
            latent_state=latent_state,
            autoencoder_type=autoencoder_type,
            **kwargs,
        )
