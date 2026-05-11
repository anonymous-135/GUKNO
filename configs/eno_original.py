from configs.common import get_config as get_common_config
import ml_collections


def get_config():
    """Get the default hyperparameter configuration."""
    config = get_common_config()
    config.model = "ENO"

    config.optim = optim = ml_collections.ConfigDict()
    optim.optimizer = "eno"
    optim.eno_optimizer = "adam"
    optim.operator_learning_rate = 1e-3
    optim.energy_learning_rate = 1e-4
    optim.lr_schedule = "constant"
    optim.warmup_steps = 1000
    optim.max_norm = 50.0
    optim.grad_accum_steps = 1

    config.arch = arch = ml_collections.ConfigDict()
    arch.hidden_dim = 200
    arch.num_layers = 3
    arch.activation = "tanh"
    arch.kernel_init = "xavier_normal" # not mentioned in paper, but considered default for tanh
    arch.G = "dx" # either "-1", "dx", or "dxx"

    config.dataloader.noise = 0.0

    config.loss_fn = loss_fn = ml_collections.ConfigDict()
    loss_fn.weights = weights = ml_collections.ConfigDict()
    weights.u_loss = 1.0
    weights.hamiltonian_pde_loss = 1e-4 # {1e-8, 1e-7, ---, 1e-1}

    return config
