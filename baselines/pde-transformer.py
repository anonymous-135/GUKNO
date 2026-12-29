import argparse
from importlib import import_module
import os
import sys
from pathlib import Path

# GPU visibility must be configured before Torch and Lightning are imported.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from gukno.utils.device_selection import non_negative_int, select_gpu_from_argv

select_gpu_from_argv(sys.argv[1:])

import lightning as pl
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger


# Allow imports from the vendored PDE-Transformer package.
PDE_TRANSFORMER_ROOT = PROJECT_ROOT / "baselines" / "pde-transformer"
PDETRANSFORMER_PATCH_SIZE = 4
PDETRANSFORMER_WINDOW_SIZE = 8

if str(PDE_TRANSFORMER_ROOT) not in sys.path:
    sys.path.insert(0, str(PDE_TRANSFORMER_ROOT))

from examples.utils.args_utils import add_config_args, load_selected_config, update_config_from_args
from examples.utils.model_ids import normalize_run_name
from examples.utils.problem_specs import get_problem_spec
from baselines.pdetransformer_adapter import (
    make_lightning_module,
)


class PDETransformerDataModule(pl.LightningDataModule):
    def __init__(
        self,
        dataloaders_module,
        batch_size: int,
        steps: int,
        spatial_skips: int,
        temporal_skips: int,
        seed: int,
        train_split: str,
        val_split: str,
    ):
        super().__init__()
        self.dataloaders_module = dataloaders_module
        self.batch_size = batch_size
        self.steps = steps
        self.spatial_skips = spatial_skips
        self.temporal_skips = temporal_skips
        self.seed = seed
        self.train_split = train_split
        self.val_split = val_split

    def _make_loader(self, split: str):
        # The project dataloaders already return batched grain datasets.
        return self.dataloaders_module.get_dataloaders(
            split=split,
            batch_size=self.batch_size,
            steps=self.steps,
            spatial_skips=self.spatial_skips,
            temporal_skips=self.temporal_skips,
            seed=self.seed,
        )

    @staticmethod
    def _to_training_batch(batch):
        u0, u_traj = batch
        u0 = torch.as_tensor(u0, dtype=torch.float32)
        u_traj = torch.as_tensor(u_traj, dtype=torch.float32)

        if u0.ndim == 3:
            u0 = u0.unsqueeze(0)
        if u_traj.ndim == 4:
            u_traj = u_traj.unsqueeze(0)

        # Input format from project loaders: u0=[B, H, W, C], u_traj=[B, T, H, W, C].
        # PDE-Transformer expects [B, T, C, H, W].
        # Move channels to position 2 and rearrange spatial dims.
        u0 = u0.permute(0, 3, 1, 2)  # [B, C, H, W]
        u_traj = u_traj.permute(0, 1, 4, 2, 3)  # [B, T, C, H, W]
        data = torch.cat((u0.unsqueeze(1), u_traj), dim=1)  # [B, T+1, C, H, W]

        bsz = data.shape[0]
        labels = torch.zeros((bsz, 1), dtype=torch.long)

        return {
            "data": data,
            "loading_metadata": {"dataset_idx": labels.clone()},
            "physical_metadata": {"PDE": labels},
        }

    def train_dataloader(self):
        source = self._make_loader(self.train_split)

        def iterator():
            for batch in source:
                yield self._to_training_batch(batch)

        return iterator()

    def val_dataloader(self):
        source = self._make_loader(self.val_split)

        def iterator():
            for batch in source:
                yield self._to_training_batch(batch)

        return iterator()


def parse_args(argv=None):
    config = load_selected_config(argv, "pde_transformer")

    parser = argparse.ArgumentParser(description="Train PDETransformer on project PDE datasets.")
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["ce", "zk"],
        help="Dataset name (ce, zk).",
    )
    parser.add_argument("--config", type=str, default="pde_transformer")
    parser.add_argument(
        "--seed",
        type=non_negative_int,
        default=config.seed,
        help=f"Random seed for training (default: {config.seed}).",
    )
    parser.add_argument(
        "--gpu",
        type=non_negative_int,
        default=None,
        help="Physical GPU index to expose to this training process.",
    )
    add_config_args(parser, config)
    args = parser.parse_args(argv)
    update_config_from_args(config, args)
    return args, config


def load_dataloaders_module(dataset: str):
    return import_module(f"examples.{dataset}.dataloaders")


def resolve_dt(config, problem_spec) -> float:
    if config.dt is not None:
        return config.dt
    return problem_spec.train_dt * config.temporal_skips


def infer_num_channels(dataloaders_module, channels: int | None, problem_spec=None) -> int:
    if channels is not None:
        return channels

    if problem_spec is not None:
        return int(problem_spec.train_channels)

    if hasattr(dataloaders_module, "MEAN"):
        return int(len(dataloaders_module.MEAN))

    raise ValueError("Could not infer channel count. Pass --channels explicitly.")


def resolve_run_name(config) -> str:
    return normalize_run_name("pdetransformer", config.dataset, config.run_name)


def resolve_logdir(config) -> str:
    return config.logdir or f"logs/pde-transformer-{config.dataset}"


def resolve_wandb_project(config) -> str:
    return config.wandb_project or config.dataset


def resolve_wandb_tags(config) -> list[str]:
    if config.wandb_tags is not None:
        return parse_wandb_tags(config.wandb_tags)
    return ["pde-transformer", config.dataset]


def resolve_resume_checkpoint(checkpoint_dir: Path, resume: bool) -> str | None:
    if not resume:
        return None

    for filename in ("last.ckpt", "best.ckpt"):
        checkpoint_path = checkpoint_dir / filename
        if checkpoint_path.exists():
            return str(checkpoint_path)

    return None


def make_wandb_config(config, channels: int, run_name: str, logdir: str) -> dict:
    payload = dict(config.items()) if hasattr(config, "items") else vars(config).copy()
    payload.update(
        {
            "dataset": config.dataset,
            "model": "PDETransformer",
            "model_type": config.model_type,
            "in_channels": channels,
            "out_channels": channels,
            "patch_size": config.patch_size,
            "window_size": config.window_size,
            "periodic": config.periodic,
            "carrier_token_active": config.carrier_token_active,
            "lightning_module": config.lightning_module,
            "optimizer": config.optimizer,
            "monitor": config.monitor,
            "dt": config.dt,
            "trajectory_steps": config.steps,
            "training_steps": config.num_steps,
            "resolved_run_name": run_name,
            "resolved_logdir": logdir,
            "checkpoint_dir": config.checkpoint_dir,
        }
    )
    return payload


def parse_wandb_tags(tags: str) -> list[str]:
    return [tag.strip() for tag in tags.split(",") if tag.strip()]


def main():
    args, config = parse_args()
    if config.dataset is None:
        raise ValueError("Dataset must be provided via config or --dataset.")
    problem_spec = get_problem_spec(config.dataset)
    config.dt = resolve_dt(config, problem_spec)
    dataloaders_module = load_dataloaders_module(config.dataset)
    channels = infer_num_channels(dataloaders_module, config.channels, problem_spec)
    run_name = resolve_run_name(config)
    logdir = resolve_logdir(config)

    pl.seed_everything(config.seed)

    datamodule = PDETransformerDataModule(
        dataloaders_module=dataloaders_module,
        batch_size=config.batch_size,
        steps=config.steps,
        spatial_skips=config.spatial_skips,
        temporal_skips=config.temporal_skips,
        seed=config.seed,
        train_split=config.train_split,
        val_split=config.val_split,
    )

    lightning_module = make_lightning_module(
        sample_size=config.sample_size,
        channels=channels,
        dt=config.dt,
        lr=config.lr,
        dataset=config.dataset,
        spatial_skips=config.spatial_skips,
        temporal_skips=config.temporal_skips,
        trajectory_steps=config.steps,
        patch_size=config.patch_size,
        window_size=config.window_size,
    )

    run_dir = Path(logdir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = Path(config.checkpoint_dir) / run_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    resume_checkpoint = resolve_resume_checkpoint(checkpoint_dir, config.resume)

    checkpoint_cb = ModelCheckpoint(
        dirpath=str(checkpoint_dir),
        save_last=True,
        save_top_k=1,
        monitor="val/loss_epoch",
        mode="min",
        filename="best",
    )

    devices = int(config.devices) if config.devices.isdigit() else config.devices
    logger = True

    if not config.disable_wandb:
        logger = WandbLogger(
            project=resolve_wandb_project(config),
            entity=config.wandb_entity,
            name=run_name,
            save_dir=str(run_dir),
            offline=config.wandb_offline,
            log_model=config.wandb_log_model,
            tags=resolve_wandb_tags(config),
        )
        logger.log_hyperparams(make_wandb_config(config, channels, run_name, logdir))

    trainer = pl.Trainer(
        accelerator=config.accelerator,
        devices=devices,
        max_epochs=config.max_epochs,
        max_steps=config.num_steps,
        callbacks=[checkpoint_cb],
        default_root_dir=str(run_dir),
        logger=logger,
        log_every_n_steps=10,
        limit_train_batches=config.limit_train_batches,
        limit_val_batches=config.limit_val_batches,
    )

    if resume_checkpoint is not None:
        print(f"Resuming PDETransformer from checkpoint {resume_checkpoint}")
    trainer.fit(lightning_module, datamodule=datamodule, ckpt_path=resume_checkpoint)
    print(f"Saved PDETransformer checkpoints to {checkpoint_dir}")


if __name__ == "__main__":
    # Ensure script can be run from repository root with:
    # uv run baselines/pde-transformer.py --batch_size 32 --steps 8 --max_epochs 100
    os.chdir(PROJECT_ROOT)
    main()
