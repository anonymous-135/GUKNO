from configs.common import get_config as get_common_config
import ml_collections


def get_config():
    """Get the default iGUKNO hyperparameter configuration."""
    config = get_common_config()
    config.model = "igukno"

    config.optim = optim = ml_collections.ConfigDict()
    optim.learning_rate = 1e-4
    optim.optimizer = "adamw"
    optim.stiefel_learning_rate = None
    optim.lr_schedule = "cosine"
    optim.warmup_steps = 1000
    optim.max_norm = 1.0
    optim.grad_accum_steps = 1

    config.arch = arch = ml_collections.ConfigDict()
    arch.kernel_init = "orthogonal"
    arch.latent_state = "function"
    arch.autoencoder_type = "glow"
    arch.rollout_type = "physical"
    arch.stiefel_method = "muon"
    arch.hidden_dim = 160
    arch.num_layers = 3
    arch.modes = 16
    arch.original_fno_backbone = False
    arch.shared_params = False
    arch.fno_channel_dropout = 0.0
    arch.pre_activation = False
    arch.norm = None
    arch.autoencoder_args = ml_collections.ConfigDict()
    arch.autoencoder_args.num_layers = 4
    arch.koopman_matrix = "unitary_factorized"
    arch.convert_complex_to_real = False
    arch.gram_matrix = True
    arch.koopman_dim = 175
    arch.koopman_rank = 0.85
    arch.koopman_dropout = 0.0
    arch.eigval_network = True
    arch.eigval_network_type = "siren"
    arch.eigval_w0 = 30.0
    arch.eigval_w0_initial = 30.0
    arch.gram_identity_init = True
    arch.gram_dense_parameterization = True
    arch.stiefel_dense_parameterization = True
    arch.dt = None
    arch.dt_koop = None

    config.dataloader.noise = 0.0

    config.loss_fn = loss_fn = ml_collections.ConfigDict()
    loss_fn.error_metric = "mse"
    loss_fn.koopman_steps = 2
    loss_fn.repeat_steps = 4
    loss_fn.backprop_steps = loss_fn.koopman_steps * loss_fn.repeat_steps
    loss_fn.nll = True

    loss_fn.weights = weights = ml_collections.ConfigDict()
    weights.autoencoder_loss = 0.0
    weights.u_loss = 3.0
    weights.koop_loss = 20.0
    weights.nll_loss = 0.001
    weights.latent_l2_loss = 1e-6
    weights.latent_mean_loss = 0.0

    return config
