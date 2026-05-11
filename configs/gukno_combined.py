from configs.common import get_config as get_common_config
import ml_collections


def get_config():
    """Get the default hyperparameter configuration."""
    config = get_common_config()
    config.model = "gukno_combined"

    config.optim = optim = ml_collections.ConfigDict()
    optim.learning_rate = 1e-3
    optim.optimizer = "muon"
    optim.stiefel_learning_rate = None
    optim.lr_schedule = "cosine"
    optim.warmup_steps = 1000
    optim.max_norm = 1.0
    optim.grad_accum_steps = 1

    config.arch = arch = ml_collections.ConfigDict()
    arch.kernel_init = "orthogonal"
    arch.latent_state = "combined"
    arch.rollout_type = "latent"
    arch.stiefel_method = "cayley"
    arch.hidden_dim = 96
    arch.num_layers = 3
    arch.modes = 16
    arch.original_fno_backbone = False
    arch.shared_params = False
    arch.fno_channel_dropout = 0.0
    arch.pre_activation = True
    arch.norm = "group_norm"
    arch.koopman_matrix = "orthogonal_factorized"
    arch.convert_complex_to_real = False
    arch.gram_matrix = True
    arch.koopman_dim = 96
    arch.koopman_rank = 0.85
    arch.koopman_dropout = 0.0
    arch.eigval_network = True
    arch.dt = None
    arch.dt_koop = None

    config.dataloader.noise = 0.0

    config.loss_fn = loss_fn = ml_collections.ConfigDict()
    loss_fn.error_metric = "mse"
    loss_fn.koopman_steps = 4
    loss_fn.repeat_steps = 2
    loss_fn.backprop_steps = 8
    loss_fn.koopman_target = "full"
    loss_fn.koopman_normalized = False

    loss_fn.weights = weights = ml_collections.ConfigDict()
    weights.autoencoder_loss = 1.0
    weights.u_loss = 1.0
    weights.koop_loss = 10.0

    return config
