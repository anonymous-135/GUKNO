from configs.igukno import get_config as get_igukno_config


def get_config():
    """Recommended complex-latent iGUKNO with unitary_factorized Koopman evolution."""
    config = get_igukno_config()
    config.arch.koopman_matrix = "unitary_factorized"
    config.arch.convert_complex_to_real = False
    return config
