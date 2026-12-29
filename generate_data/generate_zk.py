import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as random
import numpy as np
from array_record.python import array_record_module  # ty:ignore[unresolved-import]
from safetensors.numpy import save

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from jax_irk import Dx, Dxx, make_irk_solve
from examples.zk.conserved_quantities import H as zk_H
from examples.zk.conserved_quantities import N as zk_N
from generate_data.generate_ic_truncated_fourier import (
    TruncatedFourierICConfig,
    TruncatedFourierICSampler,
)


def f(t, u, args):
    del t
    eta = args["eta"]
    dx = args["dx"]
    dy = args["dy"]
    ny = args["Ny"]
    nx = args["Nx"]
    spatial_order = args["spatial_order"]

    u2d = u.reshape(ny, nx)
    rhs = -Dx(
        eta / 2.0 * u2d**2
        + Dxx(u2d, dx, axis=1, order=spatial_order)
        + Dxx(u2d, dy, axis=0, order=spatial_order),
        dx,
        axis=1,
        order=spatial_order,
    )
    return rhs.ravel()


def sample_to_raw(sample: dict, dtype: np.dtype) -> bytes:
    arrays = {
        "data": np.ascontiguousarray(sample["data"], dtype=dtype),
    }
    return save(arrays)


def _relative_conserved_quantity_error(quantity: jax.Array, initial_quantity: jax.Array) -> jax.Array:
    diff = quantity - initial_quantity[:, None]
    denominator = (initial_quantity.conj() * initial_quantity).real[:, None] + 1e-6
    return (diff.conj() * diff).real / denominator


def _update_error_stats(stats: dict[str, dict[str, float]], name: str, err: jax.Array) -> None:
    values = np.asarray(jnp.ravel(err), dtype=np.float64)
    entry = stats.setdefault(name, {"sum": 0.0, "count": 0, "max": 0.0, "values": []})
    entry["sum"] += float(values.sum())
    entry["count"] += int(values.size)
    entry["max"] = max(entry["max"], float(values.max()))
    entry["values"].append(values)


def _summarize_error_stats(stats: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    summary = {}
    for name, values in stats.items():
        all_values = np.concatenate(values["values"]) if values["values"] else np.asarray([], dtype=np.float64)
        summary[name] = {
            "mean": values["sum"] / values["count"] if values["count"] else float("nan"),
            "max": values["max"],
            "p50": float(np.quantile(all_values, 0.5)) if all_values.size else float("nan"),
            "p90": float(np.quantile(all_values, 0.9)) if all_values.size else float("nan"),
            "p99": float(np.quantile(all_values, 0.99)) if all_values.size else float("nan"),
            "p999": float(np.quantile(all_values, 0.999)) if all_values.size else float("nan"),
        }
    return summary


def _update_zk_conserved_quantity_stats(
    stats: dict[str, dict[str, float]],
    trajectories: np.ndarray,
    dx: float,
    dy: float,
    spatial_order: int = 4,
) -> None:
    u = jnp.asarray(trajectories)
    u0 = u[:, 0]
    quantity_n = zk_N(u, dx=dx, dy=dy, axes=(-2, -1))
    quantity_n0 = zk_N(u0, dx=dx, dy=dy, axes=(-2, -1))
    quantity_h = zk_H(
        u,
        dx=dx,
        dy=dy,
        axes=(-2, -1),
        derivative_order=spatial_order,
        eta=6.0,
    )
    quantity_h0 = zk_H(
        u0,
        dx=dx,
        dy=dy,
        axes=(-2, -1),
        derivative_order=spatial_order,
        eta=6.0,
    )

    _update_error_stats(stats, "N", _relative_conserved_quantity_error(quantity_n, quantity_n0))
    _update_error_stats(stats, "H", _relative_conserved_quantity_error(quantity_h, quantity_h0))


def generate_zk_array_record(
    output_dir: str,
    split: str,
    total_samples: int,
    t: jax.Array,
    batch_size: int = 1_000,
    shard_size: int = 1_000,
    options: str = "group_size:1,zstd:1,window_log:12",
    seed: int = 0,
    nx: int = 128,
    ny: int = 128,
    domain_length: float = 20.0,
    cutoff: int = 5,
    spatial_order: int = 4,
    max_newton: int = 10,
    max_gmres: int = 50,
    max_backtrack: int = 10,
    newton_tol: float = 1e-6,
    dtype: jnp.dtype = jnp.float32,
    adaptive_override: bool | None = None,
    temporal_skips: int = 1,
    spatial_skips: int = 1,
    overwrite: bool = False,
) -> None:
    os.makedirs(output_dir, exist_ok=True)

    if split not in {"train", "validation", "long_test", "highdef_test"}:
        raise ValueError("split must be one of: train, validation, long_test, highdef_test")
    if total_samples <= 0:
        raise ValueError("total_samples must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if shard_size <= 0:
        raise ValueError("shard_size must be positive")
    if temporal_skips <= 0:
        raise ValueError("temporal_skips must be positive")
    if spatial_skips <= 0:
        raise ValueError("spatial_skips must be positive")

    metadata_path = Path(output_dir) / f"{split}_metadata.json"
    existing_shards = sorted(Path(output_dir).glob(f"{split}_*_of_*.array_record"))
    if (existing_shards or metadata_path.exists()) and not overwrite:
        raise FileExistsError(
            f"Found existing shards or metadata for split '{split}' in {output_dir}. "
            "Pass --overwrite to remove them before generating new shards."
        )
    if overwrite:
        for shard_path in existing_shards:
            shard_path.unlink()
        if metadata_path.exists():
            metadata_path.unlink()

    t = t.astype(dtype)
    nt = int(t.shape[0])
    np_dtype = np.float64 if dtype == jnp.float64 else np.float32
    dx = domain_length / nx
    dy = domain_length / ny
    adaptive = False if adaptive_override is None else adaptive_override

    args = {
        "eta": 6.0,
        "dx": dx,
        "dy": dy,
        "Ny": ny,
        "Nx": nx,
        "spatial_order": spatial_order,
    }
    solve = make_irk_solve(
        f,
        t=t,
        args=args,
        method="gauss_legendre",
        adaptive=adaptive,
        max_newton=max_newton,
        max_gmres=max_gmres,
        max_backtrack=max_backtrack,
        newton_tol=newton_tol,
        jit_compile=True,
    )

    ic_sampler = TruncatedFourierICSampler(
        TruncatedFourierICConfig(
            grid_shape=(ny, nx),
            domain_length=domain_length,
            batch_size=1,
            cutoff=cutoff,
            dtype=dtype,
        )
    )

    seed_offsets = {
        "train": 0,
        "validation": 1_000_000,
        "long_test": 3_000_000,
        "highdef_test": 4_000_000,
    }
    split_seed = seed + seed_offsets[split]
    base_key = random.key(split_seed)

    def sample_u0_batch(start_index: int, current_batch_size: int) -> jax.Array:
        sample_indices = jnp.arange(start_index, start_index + current_batch_size, dtype=jnp.uint32)
        keys = jax.vmap(lambda idx: random.fold_in(base_key, idx))(sample_indices)

        def _sample(k):
            _, u0 = ic_sampler.sample(k)
            return u0.ravel()

        return jax.vmap(_sample)(keys)

    num_shards = math.ceil(total_samples / shard_size)
    stored_shape = (
        math.ceil(nt / temporal_skips),
        math.ceil(ny / spatial_skips),
        math.ceil(nx / spatial_skips),
    )

    print(
        f"Generating {total_samples} ZK trajectories for split='{split}' "
        f"(solve batch_size={batch_size}, shard_size={shard_size}, adaptive={adaptive}, seed={split_seed})"
    )
    print(
        f"Solve grid=(t={nt}, y={ny}, x={nx}), skips=(t={temporal_skips}, space={spatial_skips}), "
        f"stored shape={stored_shape}, dtype={np_dtype.__name__}"
    )
    print(f"Writing {num_shards} shards to {output_dir}")

    total_start = time.time()
    written = 0
    conserved_quantity_stats: dict[str, dict[str, float]] = {}
    stored_dy = domain_length / stored_shape[-2]
    stored_dx = domain_length / stored_shape[-1]

    for shard_idx in range(num_shards):
        shard_sample_start = shard_idx * shard_size
        samples_in_shard = min(shard_size, total_samples - shard_sample_start)
        shard_start = time.time()
        shard_path = os.path.join(
            output_dir,
            f"{split}_{shard_idx:05d}_of_{num_shards:05d}.array_record",
        )
        writer = array_record_module.ArrayRecordWriter(shard_path, options=options)
        shard_written = 0

        try:
            while shard_written < samples_in_shard:
                current_batch_size = min(batch_size, samples_in_shard - shard_written)
                global_start = shard_sample_start + shard_written

                ic_batch = sample_u0_batch(global_start, current_batch_size)
                trajectories = solve(ic_batch).block_until_ready()
                trajectories_np = np.asarray(trajectories, dtype=np_dtype).reshape(-1, nt, ny, nx)
                trajectories_np = trajectories_np[:, ::temporal_skips, ::spatial_skips, ::spatial_skips]
                _update_zk_conserved_quantity_stats(
                    conserved_quantity_stats,
                    trajectories_np,
                    dx=stored_dx,
                    dy=stored_dy,
                    spatial_order=spatial_order,
                )

                for i in range(trajectories_np.shape[0]):
                    writer.write(sample_to_raw({"data": trajectories_np[i]}, np_dtype))

                shard_written += trajectories_np.shape[0]
        finally:
            writer.close()

        written += shard_written

        elapsed = time.time() - shard_start
        print(
            f"Shard {shard_idx + 1}/{num_shards}: wrote {shard_written} samples "
            f"to {shard_path} in {elapsed:.2f}s (total {written}/{total_samples})"
        )

    print(f"Done. Wrote {written} samples in {time.time() - total_start:.2f}s")
    conserved_quantity_errors = _summarize_error_stats(conserved_quantity_stats)
    solve_dt = (float(t[-1]) - float(t[0])) / (nt - 1)
    stored_dt = solve_dt * temporal_skips
    print("Conserved quantity nMSE stats:")
    for name, values in conserved_quantity_errors.items():
        print(
            f"  {name}: mean={values['mean']:.6e}, max={values['max']:.6e}, "
            f"p50={values['p50']:.6e}, p90={values['p90']:.6e}, "
            f"p99={values['p99']:.6e}, p999={values['p999']:.6e}"
        )

    metadata = {
        "problem": "zk",
        "split": split,
        "total_samples": total_samples,
        "written_samples": written,
        "nx": nx,
        "ny": ny,
        "eta": 6.0,
        "domain_length": domain_length,
        "cutoff": cutoff,
        "spatial_order": spatial_order,
        "dtype": np_dtype.__name__,
        "adaptive": adaptive,
        "method": "gauss_legendre",
        "max_newton": max_newton,
        "max_gmres": max_gmres,
        "max_backtrack": max_backtrack,
        "newton_tol": newton_tol,
        "time_start": float(t[0]),
        "time_end": float(t[-1]),
        "nt": nt,
        "solve_dt": solve_dt,
        "stored_dt": stored_dt,
        "temporal_skips": temporal_skips,
        "spatial_skips": spatial_skips,
        "stored_shape": list(stored_shape),
        "seed": seed,
        "split_seed": split_seed,
        "ic_include_offset": True,
        "ic_max_abs": 1.0,
        "conserved_quantity_error_metric": "nMSE",
        "conserved_quantity_nMSE": conserved_quantity_errors,
        "conserved_quantity_error_epsilon": 1e-6,
        "conserved_quantity_evaluation_grid": "stored",
        "conserved_quantity_derivative_method": "central_difference",
        "conserved_quantity_derivative_order": spatial_order,
        "conserved_quantity_hamiltonian_derivative_method": "central_difference",
        "conserved_quantity_hamiltonian_definition": (
            "periodic_centered_finite_difference_discrete"
        ),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote metadata to {metadata_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="data/zk")
    parser.add_argument(
        "--split",
        type=str,
        choices=["train", "validation", "long_test", "highdef_test"],
        required=True,
    )
    parser.add_argument("--total_samples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--shard_size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--nx", type=int, default=None)
    parser.add_argument("--ny", type=int, default=None)
    parser.add_argument("--domain_length", type=float, default=20.0)
    parser.add_argument("--cutoff", type=int, default=5)
    parser.add_argument("--spatial_order", type=int, default=4)
    parser.add_argument("--options", type=str, default="group_size:1,zstd:1,window_log:12")
    parser.add_argument("--max_newton", type=int, default=10)
    parser.add_argument("--max_gmres", type=int, default=50)
    parser.add_argument("--max_backtrack", type=int, default=10)
    parser.add_argument("--newton_tol", type=float, default=1e-6)
    parser.add_argument("--x64", action="store_true", help="Enable JAX x64 and generate float64 data")
    parser.add_argument("--spatial_skips", type=int, default=None)
    parser.add_argument("--temporal_skips", type=int, default=None)
    adaptive_group = parser.add_mutually_exclusive_group()
    adaptive_group.add_argument("--adaptive", action="store_true", help="Force adaptive time stepping")
    adaptive_group.add_argument("--fixed_step", action="store_true", help="Force fixed-step time stepping")
    parser.add_argument("--nt", type=int, default=None, help="Number of time steps (overrides default based on split)")
    parser.add_argument("--t_end", type=float, default=None, help="Final time (defaults to 1 except long_test=50)")
    parser.add_argument("--overwrite", action="store_true")
    cli_args = parser.parse_args()

    if cli_args.x64:
        jax.config.update("jax_enable_x64", True)
    dtype = jnp.float64 if cli_args.x64 else jnp.float32

    def get_split_config(split: str, nt: int | None, t_end: float | None) -> tuple[int, jax.Array]:
        if split == "train":
            return 10_000, jnp.linspace(0.0, 1.0 if t_end is None else t_end, nt if nt is not None else 257, dtype=dtype)
        if split == "validation":
            return 100, jnp.linspace(0.0, 1.0 if t_end is None else t_end, nt if nt is not None else 257, dtype=dtype)
        if split == "long_test":
            return 100, jnp.linspace(0.0, 50.0 if t_end is None else t_end, nt if nt is not None else 6401, dtype=dtype)
        if split == "highdef_test":
            return 100, jnp.linspace(0.0, 1.0 if t_end is None else t_end, nt if nt is not None else 513, dtype=dtype)
        raise ValueError(f"Unknown split: {split}")

    split_name = cli_args.split
    split_total, split_t = get_split_config(split_name, cli_args.nt, cli_args.t_end)
    if cli_args.total_samples is not None:
        split_total = cli_args.total_samples

    highdef = split_name == "highdef_test"
    nx = cli_args.nx if cli_args.nx is not None else (512 if highdef else 128)
    ny = cli_args.ny if cli_args.ny is not None else (512 if highdef else 128)
    batch_size = cli_args.batch_size if cli_args.batch_size is not None else (1 if highdef else 50)
    shard_size = cli_args.shard_size if cli_args.shard_size is not None else (10 if highdef else 1_000)
    batch_size = min(batch_size, split_total)
    shard_size = min(shard_size, split_total)
    if cli_args.temporal_skips is not None:
        temporal_skips = cli_args.temporal_skips
    elif split_name in {"train", "validation"}:
        temporal_skips = 8
    elif split_name == "long_test":
        temporal_skips = 200
    else:
        temporal_skips = 1
    spatial_skips = cli_args.spatial_skips if cli_args.spatial_skips is not None else (1 if highdef else 2)
    adaptive_override = True if cli_args.adaptive else False if cli_args.fixed_step else None

    generate_zk_array_record(
        output_dir=cli_args.output_dir,
        split=split_name,
        total_samples=split_total,
        t=split_t,
        batch_size=batch_size,
        shard_size=shard_size,
        options=cli_args.options,
        seed=cli_args.seed,
        nx=nx,
        ny=ny,
        domain_length=cli_args.domain_length,
        cutoff=cli_args.cutoff,
        spatial_order=cli_args.spatial_order,
        max_newton=cli_args.max_newton,
        max_gmres=cli_args.max_gmres,
        max_backtrack=cli_args.max_backtrack,
        newton_tol=cli_args.newton_tol,
        dtype=dtype,
        adaptive_override=adaptive_override,
        temporal_skips=temporal_skips,
        spatial_skips=spatial_skips,
        overwrite=cli_args.overwrite,
    )
