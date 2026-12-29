import ml_collections

from configs.fno_stepper import get_config as get_fno_stepper_config


def get_config():
    """Modern U-Net stepper (baselines/unet_stepper.py).

    Optimizer, data loader and loss are the FNO stepper's, so both steppers
    train under the same protocol; only the architecture differs.
    """
    config = get_fno_stepper_config()
    config.model = "UNetStepper"
    config.arch = arch = ml_collections.ConfigDict()
    arch.hidden_dim = 64
    # Comma-separated widths per level, relative to hidden_dim (PDEArena's
    # modern U-Net uses 1,2,2,4). Four levels need sizes divisible by 8.
    arch.channel_multipliers = "1,2,2,4"
    arch.blocks_per_level = 2
    arch.norm_groups = 8
    # Predict u_{n+1} directly, like the FNO stepper (True: the increment).
    arch.residual = False
    arch.dt = None
    return config
