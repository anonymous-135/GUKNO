from configs.igukno import get_config as get_igukno_config


def get_config():
    config = get_igukno_config()
    config.arch.autoencoder_args.coupling_type = "additive"
    config.arch.autoencoder_args.scale_clamp = 1.0
    return config
