from configs.igukno_additive_coupling import get_config as get_base_config

def get_config():
    """Get the default hyperparameter configuration."""
    config = get_base_config()
    arch = config.arch

    arch.eigval_network = False

    return config
