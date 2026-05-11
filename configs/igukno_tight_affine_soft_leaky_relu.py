from configs.igukno_tight_affine_coupling import get_config as get_tight_affine_config


def get_config():
    """Tight affine iGUKNO with invertible soft-leaky activations between Glow blocks."""
    config = get_tight_affine_config()
    config.arch.autoencoder_args.inter_block_activation = "soft_leaky_relu"
    config.arch.autoencoder_args.inter_block_activation_alpha = 0.3
    config.loss_fn.nll = False
    config.loss_fn.weights.nll_loss = 0.0
    return config
