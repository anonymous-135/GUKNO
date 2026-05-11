from __future__ import annotations

import sys
from pathlib import Path

import interpax
import jax.numpy as jnp
import numpy as np
import torch
from torch.nn.functional import mse_loss


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PDE_TRANSFORMER_ROOT = PROJECT_ROOT / "baselines" / "pde-transformer"

if str(PDE_TRANSFORMER_ROOT) not in sys.path:
    sys.path.insert(0, str(PDE_TRANSFORMER_ROOT))

from pdetransformer.core.mixed_channels import PDETransformer, SingleStepSupervised


def _inference_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PDETransformerSingleStepSupervised(SingleStepSupervised):
    def __init__(
        self,
        model: PDETransformer | None = None,
        *,
        sample_size: int | None = None,
        channels: int | None = None,
        dt: float = 1.0,
        lr: float = 4e-5,
        monitor: str = "val/loss_epoch",
        optimizer: str = "adamw",
        dataset: str | None = None,
        spatial_skips: int | None = None,
        temporal_skips: int | None = None,
        trajectory_steps: int | None = None,
        patch_size: int = 4,
        window_size: int = 8,
    ):
        if model is None:
            if sample_size is None or channels is None:
                raise ValueError("Loading PDETransformer requires sample_size and channels in the checkpoint hparams.")
            model = make_pdetransformer(
                sample_size,
                channels,
                patch_size=patch_size,
                window_size=window_size,
            )
        super().__init__(model=model, monitor=monitor, optimizer=optimizer)
        self.dt = dt
        self.learning_rate = lr
        self.save_hyperparameters(ignore=["model"])

    def _batch_loss(self, batch):
        input, target, _ = self.get_input(batch)
        pred = self._rollout_torch(input, steps=target.shape[1])

        if self.normalize_channels:
            target_mean = target.mean(dim=(-2, -1), keepdim=True)
            target_std = target.std(dim=(-2, -1), keepdim=True) + 1e-4
            target = (target - target_mean) / target_std
            pred = (pred - target_mean) / target_std

        return mse_loss(pred, target)

    def training_step(self, batch, batch_idx):
        loss = self._batch_loss(batch)
        self.log("train/u_loss", loss, prog_bar=True, logger=True, on_step=True, on_epoch=False, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self._batch_loss(batch)
        self.log("val/loss", loss, prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=True)
        return {"val/loss": loss}

    def _as_torch_channel_first(self, u0) -> torch.Tensor:
        u0_array = np.asarray(u0).copy()
        if u0_array.ndim != 4:
            raise ValueError(f"Expected u0 with shape [B, ny, nx, C], got {u0_array.shape}.")
        if u0_array.shape[-1] != self.model.in_channels:
            raise ValueError(
                "Expected channel-last u0 with shape [B, ny, nx, "
                f"{self.model.in_channels}], got {u0_array.shape}."
            )

        device = next(self.parameters()).device
        return torch.as_tensor(u0_array, dtype=torch.float32, device=device).permute(0, 3, 1, 2)

    def _model_spatial_discretization(self) -> tuple[int, int]:
        sample_size = self.model.sample_size
        if isinstance(sample_size, int):
            return (sample_size, sample_size)
        sample_size = tuple(sample_size)
        if len(sample_size) != 2:
            raise ValueError(f"Expected 2D PDETransformer sample_size, got {sample_size}.")
        return sample_size

    def _is_periodic(self) -> bool:
        config = getattr(self.model, "config", None)
        if config is None:
            return True
        if isinstance(config, dict):
            return bool(config.get("periodic", True))
        return bool(getattr(config, "periodic", True))

    def _resample_spatial(self, u, spatial_discretization, interpolation_method="akima"):
        spatial_shape = tuple(u.shape[1:-1])
        target_shape = tuple(spatial_discretization)
        if spatial_shape == target_shape:
            return u

        if len(target_shape) != 2:
            raise ValueError(f"PDETransformer expects 2D spatial data, got target shape {target_shape}.")

        values = jnp.moveaxis(u, (1, 2), (0, 1))
        x = jnp.linspace(0.0, 1.0, spatial_shape[0])
        y = jnp.linspace(0.0, 1.0, spatial_shape[1])
        xq, yq = jnp.meshgrid(
            jnp.linspace(0.0, 1.0, target_shape[0]),
            jnp.linspace(0.0, 1.0, target_shape[1]),
            indexing="ij",
        )
        values = interpax.interp2d(
            xq.ravel(),
            yq.ravel(),
            x,
            y,
            values,
            method=interpolation_method,
            extrap=True,
        ).reshape(*target_shape, *values.shape[2:])

        return jnp.moveaxis(values, (0, 1), (1, 2))

    def _predict_next_torch(self, current: torch.Tensor) -> torch.Tensor:
        return self.model(current).sample

    def _rollout_torch(self, current: torch.Tensor, steps: int) -> torch.Tensor:
        preds = []
        for _ in range(steps):
            current = self._predict_next_torch(current)
            preds.append(current)
        return torch.stack(preds, dim=1)

    def predict_next(self, u0):
        """Predict one PDETransformer step as [B, ny, nx, C]."""
        output_spatial_discretization = tuple(u0.shape[1:-1])
        model_spatial_discretization = self._model_spatial_discretization()
        u0 = self._resample_spatial(u0, model_spatial_discretization)
        current = self._as_torch_channel_first(u0)
        was_training = self.training
        self.eval()
        with torch.no_grad():
            pred = self._predict_next_torch(current)
        if was_training:
            self.train()
        pred = jnp.asarray(pred.detach().cpu().permute(0, 2, 3, 1).numpy())
        if output_spatial_discretization != model_spatial_discretization:
            pred = self._resample_spatial(pred, output_spatial_discretization)
        return pred

    def inference(self, u0, t, interpolation_method="akima"):
        """
        Autoregress PDETransformer predictions and interpolate them to requested times.

        u0: array with dataloader-native shape [B, H, W, C].
        t: requested time array
        returns: jax array with shape [B, len(t), H, W, C].
        """
        t = jnp.asarray(t)
        if t.ndim != 1 or t.shape[0] == 0:
            raise ValueError("t must be a non-empty 1D array.")

        time_indices = jnp.rint(t / self.dt).astype(jnp.int32)
        on_model_grid = bool(jnp.allclose(t, time_indices * self.dt))
        steps = int(jnp.max(time_indices)) if on_model_grid else int(jnp.ceil(jnp.max(t) / self.dt))
        t_knots = jnp.arange(0, steps + 1, dtype=t.dtype) * self.dt

        output_spatial_discretization = tuple(u0.shape[1:-1])
        model_spatial_discretization = self._model_spatial_discretization()
        u0 = self._resample_spatial(
            u0,
            model_spatial_discretization,
            interpolation_method=interpolation_method,
        )
        current = self._as_torch_channel_first(u0)
        preds = [current.detach().permute(0, 2, 3, 1)]

        was_training = self.training
        self.eval()
        if on_model_grid:
            requested_steps = {int(idx) for idx in np.asarray(time_indices)}
            preds_by_step = {0: preds[0]} if 0 in requested_steps else {}

            with torch.inference_mode():
                for step in range(1, steps + 1):
                    current = self._predict_next_torch(current)
                    if step in requested_steps:
                        preds_by_step[step] = current.detach().permute(0, 2, 3, 1)

            preds = torch.stack([preds_by_step[int(idx)] for idx in np.asarray(time_indices)], dim=1)
            preds = jnp.asarray(preds.cpu().numpy())
        else:
            with torch.inference_mode():
                for _ in range(steps):
                    current = self._predict_next_torch(current)
                    preds.append(current.detach().permute(0, 2, 3, 1))

            preds = torch.stack(preds, dim=1)
            preds = jnp.asarray(preds.cpu().numpy())

        if was_training:
            self.train()

        if not on_model_grid:
            preds = interpax.interp1d(
                t,
                t_knots,
                jnp.moveaxis(preds, 1, 0),
                method=interpolation_method,
            )
            preds = jnp.moveaxis(preds, 0, 1)

        if output_spatial_discretization != model_spatial_discretization:
            batch_size, timepoints = preds.shape[:2]
            preds = self._resample_spatial(
                preds.reshape(batch_size * timepoints, *preds.shape[2:]),
                output_spatial_discretization,
                interpolation_method=interpolation_method,
            ).reshape(batch_size, timepoints, *output_spatial_discretization, preds.shape[-1])
        return preds


def make_pdetransformer(
    sample_size: int,
    channels: int,
    *,
    patch_size: int = 4,
    window_size: int = 8,
) -> PDETransformer:
    return PDETransformer(
        sample_size=sample_size,
        in_channels=channels,
        out_channels=channels,
        type="PDE-S",
        periodic=True,
        carrier_token_active=False,
        patch_size=patch_size,
        window_size=window_size,
    )


def make_lightning_module(
    *,
    sample_size: int,
    channels: int,
    dt: float,
    lr: float,
    dataset: str | None = None,
    spatial_skips: int | None = None,
    temporal_skips: int | None = None,
    trajectory_steps: int | None = None,
    patch_size: int = 4,
    window_size: int = 8,
) -> PDETransformerSingleStepSupervised:
    return PDETransformerSingleStepSupervised(
        sample_size=sample_size,
        channels=channels,
        dt=dt,
        lr=lr,
        dataset=dataset,
        spatial_skips=spatial_skips,
        temporal_skips=temporal_skips,
        trajectory_steps=trajectory_steps,
        patch_size=patch_size,
        window_size=window_size,
    )


def load_lightning_module(checkpoint_path: str | Path) -> PDETransformerSingleStepSupervised:
    model = PDETransformerSingleStepSupervised.load_from_checkpoint(
        str(checkpoint_path),
        map_location=_inference_device(),
    )
    model.eval()
    return model
