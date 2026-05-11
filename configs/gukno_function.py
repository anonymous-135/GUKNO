from configs.gukno import get_config as get_gukno_config


def get_config():
    config = get_gukno_config()
    config.model = "gukno_function"
    config.arch.latent_state = "function"
    return config
