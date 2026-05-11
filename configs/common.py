import ml_collections


def get_config():
    """Get shared runtime settings for experiment configs."""
    config = ml_collections.ConfigDict()
    config.num_steps = 5000
    config.seed = 0
    config.pickle = True  # Whether to pickle the model.

    # Run controls
    config.training = training = ml_collections.ConfigDict()
    training.log_every_steps = 1000
    training.count_params = False

    # Shared dataloader setting. Rollout length and noise are model-specific.
    config.dataloader = dataloader = ml_collections.ConfigDict()
    dataloader.batch_size = 16

    # Checkpointing
    config.checkpointing = checkpointing = ml_collections.ConfigDict()
    checkpointing.enabled = True
    checkpointing.load = True

    config.progress_bar = progress_bar = ml_collections.ConfigDict()
    progress_bar.enabled = True
    progress_bar.type = "tqdm"
    progress_bar.mode = "compact" # full/compact/minimal
    progress_bar.refresh_per_second = 2
    progress_bar.show_resources = False
    progress_bar.resource_refresh_seconds = 2.0
    progress_bar.transient = False

    # Weights & Biases
    config.wandb = wandb = ml_collections.ConfigDict()
    wandb.enabled = True

    return config
