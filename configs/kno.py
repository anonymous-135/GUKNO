from configs.common import get_config as get_common_config
import ml_collections


def get_config():
    """KNO (KoopmanLab) defaults: the authors' demo size o = 32, m = 16, r = 8."""
    config = get_common_config()
    config.model = "KNO"

    config.optim = optim = ml_collections.ConfigDict()
    # The authors use Adam (L2 weight decay 1e-4) at 5e-3 with a step decay;
    # here the shared grid of scripts/baseline_sweep.py decides.
    optim.learning_rate = 1e-3
    optim.optimizer = "adamw"
    optim.lr_schedule = "cosine"
    optim.warmup_steps = 1000
    # The optimizer's fallbacks, exposed for the command line (scripts/baseline_sweep.py).
    optim.cosine_decay_steps = 50_000
    optim.cosine_alpha = 1e-3
    optim.cosine_restart_steps = ""
    optim.cosine_restart_warmup_steps = 0
    optim.cosine_cycle_decay = 1.0
    optim.cosine_continuous = False
    optim.max_norm = 50.0
    optim.grad_accum_steps = 1

    config.arch = arch = ml_collections.ConfigDict()
    arch.operator_size = 32  # o: latent channels
    arch.modes = 16          # m: Fourier modes per axis
    arch.decompose = 8       # r: applications of I + K per time step
    arch.linear_type = True
    arch.dt = None

    config.dataloader.noise = 0.0

    config.loss_fn = loss_fn = ml_collections.ConfigDict()
    loss_fn.error_metric = "mse"
    loss_fn.koopman_steps = 4
    loss_fn.repeat_steps = 1
    loss_fn.backprop_steps = 4
    loss_fn.reconstruction_reduction = "sum"  # the authors'; "mean" averages over the rollout
    loss_fn.weights = weights = ml_collections.ConfigDict()
    weights.u_loss = 5.0                # the authors' weights
    weights.reconstruction_loss = 0.5
    return config
