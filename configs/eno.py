from configs.common import get_config as get_common_config
import ml_collections


def get_config():
    """Get the default hyperparameter configuration."""
    config = get_common_config()
    config.model = "ENO"

    config.optim = optim = ml_collections.ConfigDict()
    optim.optimizer = "eno"
    optim.eno_optimizer = "muon"
    optim.operator_learning_rate = 0.0003
    optim.energy_learning_rate = 0.0001
    optim.lr_schedule = "cosine"
    optim.warmup_steps = 1000
    # The optimizer's fallbacks, exposed for the command line (scripts/baseline_sweep.py).
    optim.cosine_decay_steps = 50_000
    optim.cosine_alpha = 1e-3
    optim.cosine_restart_steps = ""  # cycle ends for lr_schedule="cosine_warm_restarts"
    # cosine_warm_restarts only: a linear ramp over the first updates of every
    # later cycle (0 jumps to the peak), and the factor on each cycle's peak.
    optim.cosine_restart_warmup_steps = 0
    optim.cosine_cycle_decay = 1.0
    # Each cycle decays to the next cycle's peak instead of restarting.
    optim.cosine_continuous = False
    optim.max_norm = 2.
    optim.grad_accum_steps = 1

    config.arch = arch = ml_collections.ConfigDict()
    arch.hidden_dim = 300
    arch.num_layers = 5
    arch.activation = "tanh"
    arch.kernel_init = "xavier_normal"
    # One of baselines.eno.ENO_OPERATORS. Empty selects the problem's operator
    # (ProblemSpec.eno_operator).
    arch.G = ""
    # Stored steps of the time window the operator net learns, from a random
    # start in each training trajectory; inference restarts from the last
    # prediction every window. 0 is the paper's setting: one window over the
    # whole training trajectory, from its first state.
    arch.time_window_steps = 0

    config.dataloader.noise = 0.0

    config.loss_fn = loss_fn = ml_collections.ConfigDict()
    # Train on a chain of windows covering this many stored steps (a multiple of
    # arch.time_window_steps), each restarting from the model's own prediction,
    # as at inference. 0 trains on one window from a true state.
    loss_fn.rollout_steps = 0
    # The gradient is cut every this many windows; -1 never cuts it.
    loss_fn.backprop_windows = 4
    loss_fn.weights = weights = ml_collections.ConfigDict()
    weights.u_loss = 1.0
    weights.hamiltonian_pde_loss = 0.000001

    return config
