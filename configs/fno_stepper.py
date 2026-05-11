from configs.common import get_config as get_common_config
import ml_collections


def get_config():
    """Get the default hyperparameter configuration."""
    config = get_common_config()
    config.model = "FNOStepper"

    config.optim = optim = ml_collections.ConfigDict()
    optim.learning_rate = 1e-4
    optim.optimizer = "adamw"
    optim.lr_schedule = "cosine"
    optim.warmup_steps = 1000
    optim.max_norm = 50.0
    optim.grad_accum_steps = 1

    config.arch = arch = ml_collections.ConfigDict()
    arch.kernel_init = "orthogonal"
    arch.complex_weights = False
    arch.convert_complex_to_real = False
    arch.periodic_bcs = True
    arch.positional_encoding = True
    arch.norm = "group_norm"
    arch.pre_activation = False
    arch.hidden_dim = 175
    arch.num_layers = 4
    arch.modes = 16
    arch.fno_channel_dropout = 0.0
    arch.original_fno_backbone = False
    arch.shared_params = False
    arch.dt = None

    config.dataloader.noise = 0.0

    config.loss_fn = loss_fn = ml_collections.ConfigDict()
    loss_fn.error_metric = "mse"
    loss_fn.koopman_steps = 4
    loss_fn.repeat_steps = 1
    loss_fn.backprop_steps = 4

    loss_fn.weights = weights = ml_collections.ConfigDict()
    weights.u_loss = 1.0

    return config
