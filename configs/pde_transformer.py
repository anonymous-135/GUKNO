from pathlib import Path

import ml_collections


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def get_config():
    """Get the PyTorch PDE-Transformer training configuration."""
    config = ml_collections.ConfigDict()

    config.model = "PDETransformer"
    config.model_type = "PDE-S"
    config.lightning_module = "SingleStepSupervised"
    config.seed = 0

    # Mirrors baselines/pde-transformer.py argparse defaults.
    config.dataset = None
    config.batch_size = 32
    config.steps = 1
    config.num_steps = 5000
    config.spatial_skips = 1
    config.temporal_skips = 1
    config.train_split = "train"
    config.val_split = "validation"
    config.max_epochs = 100
    config.lr = 4e-5
    config.sample_size = 64
    config.channels = None
    config.dt = None
    config.accelerator = "auto"
    config.devices = "1"
    config.logdir = None
    config.checkpoint_dir = str(
        PROJECT_ROOT / "baselines" / "checkpoints" / "pdetransformer"
    )
    config.run_name = None
    config.resume = True
    config.limit_train_batches = 1.0
    config.limit_val_batches = 1.0

    # PyTorch optimizer/model constants used by the baseline script.
    config.optimizer = "adamw"
    config.weight_decay = 1e-15
    config.patch_size = 4
    config.window_size = 8
    config.periodic = True
    config.carrier_token_active = False
    config.monitor = "val/loss_epoch"

    config.disable_wandb = False
    config.wandb_project = None
    config.wandb_entity = None
    config.wandb_offline = False
    config.wandb_log_model = False
    config.wandb_tags = None

    return config
