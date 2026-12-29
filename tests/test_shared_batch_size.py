from importlib import import_module
from pathlib import Path

import pytest

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
# PDE-Transformer is a PyTorch baseline with its own flat configuration.
CONFIG_NAMES = sorted(
    ".".join(path.relative_to(CONFIG_DIR).with_suffix("").parts)
    for path in CONFIG_DIR.rglob("*.py")
    if path.stem not in {"__init__", "common", "pde_transformer"}
)


@pytest.mark.parametrize("name", CONFIG_NAMES)
def test_every_model_uses_the_shared_batch_size(name):
    shared = import_module("configs.common").get_config().dataloader.batch_size
    config = import_module(f"configs.{name}").get_config()

    assert config.dataloader.batch_size == shared
