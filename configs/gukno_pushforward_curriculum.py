"""Configuration used by the canonical staged GUKNO curriculum."""

from configs.gukno import get_config as get_gukno_config


def get_config():
    config = get_gukno_config()

    # Flat metadata leaves make every curriculum stage visible in the CLI and
    # W&B config without changing the model architecture or loss interface.
    config.pushforward_curriculum_variant = "fixed8_pushforward"
    config.curriculum_horizon = 8
    config.curriculum_stage = 0
    # The checkpoint/model name remains descriptive, while staged W&B runs use
    # a compact stable ID to stay below artifact-name limits and resume cleanly.
    config.wandb.run_id = ""
    config.wandb.resume_mode = "allow"
    return config
