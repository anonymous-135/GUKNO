from configs.gukno import get_config as get_base_config

def get_config():
    """The Gram factor is learned by gradient descent, not calibrated.

    This was the default before corpus calibration. Use it with the curriculum's
    ``loss_fn.gram_regularizer=condition`` to bound the condition number.
    """
    config = get_base_config()
    config.arch.gram_trainable = True
    config.gram_calibration.enabled = False

    return config
