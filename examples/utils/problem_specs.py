from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Callable

import jax.numpy as jnp


MetricFn = Callable[..., jnp.ndarray]


@dataclass(frozen=True)
class ConservedQuantitySpec:
    label: str
    fn: MetricFn
    axes: tuple[int, ...] | None = None


@dataclass(frozen=True)
class ProblemSpec:
    name: str
    spatial_dims: int
    spatial_axes: tuple[int, ...]
    domain: tuple[float, ...]
    periodic: bool = True
    t_end_train: float = 50.0
    t_end_inference: float | None = None
    default_eval_steps: int | str = "all"
    channel_names: tuple[str, ...] = ("u",)
    conserved_quantities: tuple[ConservedQuantitySpec, ...] = ()
    plot_complex_abs: bool = False
    train_spatial_discretization: tuple[int, ...] = (64,)
    train_temporal_resolution: int = 65
    train_channels: int = 1
    train_complex_valued: bool = False
    train_periodic_bcs: bool = True
    wandb_project: str | None = None
    validation_steps: int | None = None
    grad_accum_batch_size: int | None = None
    eno_supported: bool = False
    eno_channels: int | None = None
    # The operator G in du/dt = G(dH/du) that ENO is given (see ENO_OPERATORS).
    eno_operator: str = "dx"

    def metadata_path(self, split: str) -> Path:
        return Path("data") / self.name / f"{split}_metadata.json"

    def split_metadata(self, split: str) -> dict | None:
        path = self.metadata_path(split)
        if not path.exists():
            return None
        return json.loads(path.read_text())

    def dt_for_split(self, split: str) -> float:
        metadata = self.split_metadata(split)
        if metadata is not None:
            if "stored_dt" in metadata:
                return float(metadata["stored_dt"])
            nt = int(metadata["nt"])
            if nt <= 1:
                raise ValueError(f"Metadata for split '{split}' has nt={nt}; expected nt > 1.")
            solve_dt = (float(metadata["time_end"]) - float(metadata["time_start"])) / (nt - 1)
            return solve_dt * int(metadata.get("temporal_skips", 1))
        if split in {"train", "validation", "highdef_test"}:
            return self.train_dt
        return self.inference_t_end / (self.train_temporal_resolution - 1)

    def stored_t_end_for_split(self, split: str) -> float:
        metadata = self.split_metadata(split)
        if metadata is not None:
            stored_shape = metadata.get("stored_shape")
            if not stored_shape:
                return float(metadata["time_end"]) - float(metadata["time_start"])
            return self.dt_for_split(split) * (int(stored_shape[0]) - 1)
        return self.t_end_for_split(split)

    @property
    def dataloaders_module(self):
        return import_module(f"examples.{self.name}.dataloaders")

    @property
    def train_dt(self) -> float:
        metadata = self.split_metadata("train")
        if metadata is not None:
            nt = int(metadata["nt"])
            solve_dt = (float(metadata["time_end"]) - float(metadata["time_start"])) / (nt - 1)
            return solve_dt * int(metadata.get("temporal_skips", 1))
        return self.t_end_train / (self.train_temporal_resolution - 1)

    @property
    def inference_t_end(self) -> float:
        return self.t_end_train if self.t_end_inference is None else self.t_end_inference

    def t_end_for_split(self, split: str) -> float:
        metadata = self.split_metadata(split)
        if metadata is not None:
            return self.stored_t_end_for_split(split)
        if split in {"train", "validation", "highdef_test"}:
            return self.t_end_train
        return self.inference_t_end

    @property
    def t_end(self) -> float:
        return self.inference_t_end

    @property
    def eno_dataloaders_module(self):
        return import_module(f"examples.{self.name}.dataloaders_eno")

    def make_inv_standardize_fn(self):
        module = self.dataloaders_module
        if hasattr(module, "make_inv_standardize_fn"):
            return module.make_inv_standardize_fn()
        if hasattr(module, "inv_standardize"):
            return module.inv_standardize
        return lambda x: x

    def dx(self, u0) -> float:
        return float(self.domain[0]) / int(u0.shape[1])

    def spatial_coordinates(self, u) -> tuple[jnp.ndarray, ...]:
        spatial_shape = u.shape[2:-1]
        return tuple(
            jnp.linspace(0.0, length, n, endpoint=False)
            for length, n in zip(self.domain, spatial_shape, strict=True)
        )


def _build_specs() -> dict[str, ProblemSpec]:
    from examples.kdv.conserved_quantities import H as kdv_H
    from examples.kdv.conserved_quantities import M as kdv_M
    from examples.kdv.conserved_quantities import N as kdv_N
    from examples.nls.conserved_quantities import H as nls_H
    from examples.nls.conserved_quantities import N as nls_N
    from examples.nls.conserved_quantities import P as nls_P
    from examples.sw.conserved_quantities import M as sw_M
    from examples.zk.conserved_quantities import H as zk_H
    from examples.zk.conserved_quantities import N as zk_N

    return {
        "ce": ProblemSpec(
            name="ce",
            spatial_dims=2,
            spatial_axes=(-3, -2),
            domain=(1.0, 1.0),
            t_end_train=1.0,
            t_end_inference=1.0,
            default_eval_steps="all",
            channel_names=("rho", "vx", "vy", "p"),
            train_spatial_discretization=(64, 64),
            train_temporal_resolution=21,
            train_channels=4,
            wandb_project="ce-gauss",
            validation_steps=20,
            grad_accum_batch_size=8,
            # Ideal compressible Euler is Hamiltonian only with a state-dependent
            # operator, which ENO's fixed operators cannot express.
            eno_supported=False,
        ),
        "kdv": ProblemSpec(
            name="kdv",
            spatial_dims=1,
            spatial_axes=(-2,),
            domain=(20.0,),
            t_end_train=1.0,
            t_end_inference=50.0,
            default_eval_steps="all",
            train_spatial_discretization=(64,),
            train_temporal_resolution=65,
            train_channels=1,
            wandb_project="kdv",
            validation_steps=64,
            eno_supported=True,
            eno_channels=1,
            conserved_quantities=(
                ConservedQuantitySpec(r"$\mathcal{H}$", kdv_H),
                ConservedQuantitySpec(r"$\mathcal{N}$", kdv_N),
                ConservedQuantitySpec(r"$\mathcal{M}$", kdv_M),
            ),
        ),
        "nls": ProblemSpec(
            name="nls",
            spatial_dims=1,
            spatial_axes=(-2,),
            domain=(2 * float(jnp.pi),),
            t_end_train=1.0,
            t_end_inference=50.0,
            default_eval_steps="all",
            train_spatial_discretization=(64,),
            train_temporal_resolution=65,
            train_channels=1,
            train_complex_valued=True,
            wandb_project="nls",
            validation_steps=64,
            eno_supported=True,
            eno_channels=2,
            # i u_t is Hamiltonian in the real and imaginary parts of u.
            eno_operator="J",
            conserved_quantities=(
                ConservedQuantitySpec(r"$\mathcal{H}$", nls_H),
                ConservedQuantitySpec(r"$\mathcal{N}$", nls_N),
                ConservedQuantitySpec(r"$\mathcal{P}$", nls_P),
            ),
            plot_complex_abs=True,
        ),
        "sw": ProblemSpec(
            name="sw",
            spatial_dims=2,
            spatial_axes=(-3, -2),
            domain=(5.0, 5.0),
            periodic=False,
            t_end_train=1.0,
            t_end_inference=1.0,
            default_eval_steps="all",
            train_spatial_discretization=(64, 64),
            train_temporal_resolution=101,
            train_channels=1,
            train_periodic_bcs=False,
            wandb_project="sw",
            validation_steps=100,
            grad_accum_batch_size=8,
            conserved_quantities=(ConservedQuantitySpec(r"$\mathcal{M}$", sw_M),),
        ),
        "zk": ProblemSpec(
            name="zk",
            spatial_dims=2,
            spatial_axes=(-3, -2),
            domain=(20.0, 20.0),
            t_end_train=1.0,
            t_end_inference=50.0,
            default_eval_steps="all",
            train_spatial_discretization=(64, 64),
            train_temporal_resolution=33,
            train_channels=1,
            wandb_project="zk",
            validation_steps=32,
            grad_accum_batch_size=8,
            eno_supported=True,
            eno_channels=1,
            # Arrays are (y, x), and u_t = d/dx (dH/du).
            eno_operator="dx1",
            conserved_quantities=(
                ConservedQuantitySpec(r"$\mathcal{H}$", zk_H),
                ConservedQuantitySpec(r"$\mathcal{N}$", zk_N),
            ),
        ),
    }


PROBLEM_SPECS = _build_specs()


def get_problem_spec(problem: str) -> ProblemSpec:
    try:
        return PROBLEM_SPECS[problem]
    except KeyError as exc:
        supported = ", ".join(sorted(PROBLEM_SPECS))
        raise ValueError(f"Unknown problem '{problem}'. Supported problems: {supported}") from exc
