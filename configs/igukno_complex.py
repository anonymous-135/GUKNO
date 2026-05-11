from configs.igukno import get_config as get_igukno_config


def get_config():
    """Recommended complex-latent iGUKNO with a unitary factorized Koopman matrix."""
    config = get_igukno_config()
    config.arch.koopman_matrix = "unitary_factorized"
    return config
