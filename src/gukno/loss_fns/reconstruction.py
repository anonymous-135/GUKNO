"""When GUKNO is trained with an autoencoder reconstruction loss."""


def uses_reconstruction(config) -> bool:
    """Whether the loss includes ``|D(E(u)) - u|^2``.

    ``loss_fn.include_reconstruction`` decides; unset (None), the loss is used
    exactly when the encoder is not invertible. Glow satisfies ``D(E(u)) = u``
    by construction.
    """
    autoencoder = getattr(getattr(config, "arch", None), "autoencoder_type", None)
    value = getattr(getattr(config, "loss_fn", None), "include_reconstruction", None)
    if isinstance(value, str):  # from the command line
        text = value.strip().lower()
        if text not in {"true", "false", "none", ""}:
            raise ValueError("loss_fn.include_reconstruction must be true or false.")
        value = {"true": True, "false": False}.get(text)
    if value is None:
        return autoencoder == "fno"
    if autoencoder == "fno" and not value:
        raise ValueError(
            "The FNO autoencoder is not invertible and needs the reconstruction "
            "loss (loss_fn.include_reconstruction)."
        )
    return bool(value)
