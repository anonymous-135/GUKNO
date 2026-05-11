from configs.igukno import get_config as get_igukno_config


def get_config():
    """Recommended real-latent iGUKNO with orthogonal_factorized Koopman evolution."""
    config = get_igukno_config()
    config.arch.koopman_matrix = "orthogonal_factorized"
    config.arch.convert_complex_to_real = False
    return config
