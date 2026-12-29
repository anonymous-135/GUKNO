from configs.gukno import get_config as get_base_config

def get_config():
    """Real observables with a real G-orthogonal Koopman matrix (paper ablation).

    The width matches GUKNO's parameter count (2.4M). The paper trains this variant at
    learning rate 1e-3, since 3e-3 diverged. The default curriculum sets its own learning
    rates, so there also pass ``--optim.learning_rate 1e-3
    --optim.autoencoder_learning_rate 3e-4``.
    """
    config = get_base_config()
    arch = config.arch

    arch.convert_complex_to_real = True
    arch.koopman_matrix = "orthogonal_factorized"
    arch.koopman_dim = 368

    config.optim.learning_rate = 1e-3
    config.optim.autoencoder_learning_rate = 3e-4

    return config
