from configs.igukno_additive_coupling import get_config as get_base_config

def get_config():
    """Get the default hyperparameter configuration."""
    config = get_base_config()
    arch = config.arch

    arch.convert_complex_to_real = True
    arch.koopman_matrix = "orthogonal_factorized"
    arch.koopman_dim = 176

    return config
