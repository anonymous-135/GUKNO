from configs.common import get_config as get_common_config
import ml_collections


def get_config():
    """Get the default hyperparameter configuration."""
    config = get_common_config()
    config.model = "gukno"

    config.optim = optim = ml_collections.ConfigDict()
    optim.learning_rate = 1e-4
    optim.optimizer = "muon"
    optim.stiefel_learning_rate = None
    optim.lr_schedule = "cosine"
    optim.warmup_steps = 1000
    optim.max_norm = 50.0
    optim.grad_accum_steps = 1

    config.arch = arch = ml_collections.ConfigDict()
    arch.kernel_init = "orthogonal"
    arch.latent_state = "function"
    arch.rollout_type = "physical"
    arch.stiefel_method = "cayley"
    # fno
    arch.hidden_dim = 100
    arch.num_layers = 3
    arch.modes = 16
    arch.original_fno_backbone = False
    arch.shared_params = False
    arch.fno_channel_dropout = 0.0
    arch.pre_activation = False
    # koopman
    arch.koopman_matrix = "unitary_factorized"
    arch.convert_complex_to_real = False
    arch.gram_matrix = True
    arch.koopman_dim = 100
    arch.koopman_rank = 0.85
    arch.koopman_dropout = 0.0
    arch.eigval_network = True

    arch.dt = None
    arch.dt_koop = None
    arch.norm = None

    config.dataloader.noise = 0.0

    config.loss_fn = loss_fn = ml_collections.ConfigDict()
    loss_fn.error_metric = "mse"
    loss_fn.koopman_steps = 4
    loss_fn.repeat_steps = 2
    loss_fn.backprop_steps = loss_fn.koopman_steps * loss_fn.repeat_steps
    loss_fn.koopman_normalized = True

    loss_fn.weights = weights = ml_collections.ConfigDict()
    weights.autoencoder_loss = 1.0
    weights.u_loss = 1.0
    weights.koop_loss = 1.0

    return config
