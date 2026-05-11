import json
import grain
import numpy as np
from safetensors.numpy import load
import glob
from pathlib import Path

# ── Dataset constants ──
TEMPORAL_SKIPS = 1
SPATIAL_SKIPS = 1


def _t_end_for_split(split: str) -> float:
    metadata_path = Path("data/kdv") / f"{split}_metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if "stored_dt" in metadata and metadata.get("stored_shape"):
            return float(metadata["stored_dt"]) * (int(metadata["stored_shape"][0]) - 1)
        return float(metadata["time_end"]) - float(metadata["time_start"])
    return 50.0 if split == "long_test" else 1.0

def decode(data: bytes, split: str, temporal_skips=TEMPORAL_SKIPS, spatial_skips=SPATIAL_SKIPS):
    tensors = load(data)
    u = tensors["data"][::temporal_skips, ::spatial_skips]
    t_end = _t_end_for_split(split)
    t = np.linspace(0.0, t_end, u.shape[0], endpoint=True)
    x = np.linspace(0.0, 20.0, u.shape[1], endpoint=False)[:, None]
    return u, t, x

def random_points(sample, rng, num_points=200, noise=0.0):
    # should select 200 random points from u
    # and corresponding coordinates x and t
    # returns the initial condition u0 (u at t=0), the values of u at the random points, and the corresponding t and x coordinates of those points
    u, t, x = sample

    t_idx = rng.integers(u.shape[0], size=num_points)
    x_idx = rng.integers(u.shape[1], size=num_points)

    u0 = u[0, ..., None]
    values = u[t_idx, x_idx, None]
    if noise > 0:
        scale = np.sqrt(noise)
        u0 = u0 + rng.normal(0.0, scale, size=u0.shape).astype(u0.dtype)
        values = values + rng.normal(0.0, scale, size=values.shape).astype(values.dtype)
    return u0, values, t[t_idx], x[x_idx]

def get_dataloaders(
    split: str = "train",
    autotune: bool = True,
    batch_size: int = 32,
    num_points: int = 200,
    spatial_skips: int = SPATIAL_SKIPS,
    temporal_skips: int = TEMPORAL_SKIPS,
    noise: float = 0.0,
) -> grain.IterDataset:
    shard_dir = "data/kdv/"
    shard_paths = sorted(glob.glob(f"{shard_dir}/{split}*.array_record"))
    if not shard_paths:
        raise FileNotFoundError(f"No shards found for split '{split}' in {shard_dir}.")

    # Only use train samples (first TRAIN_SIZE)
    source = grain.sources.ArrayRecordDataSource(shard_paths)
    dataset = grain.MapDataset.source(source).seed(42)

    if split == "train":
        dataset = dataset.repeat().shuffle()

    dataset = (
        dataset
        .map(lambda u: decode(u, split=split, temporal_skips=temporal_skips, spatial_skips=spatial_skips))
        .random_map(
            lambda u, rng: random_points(
                u, rng, num_points=num_points, noise=noise if split == "train" else 0.0
            )
        )
    )

    if autotune:
        config = grain.experimental.pick_performance_config(
            ds=dataset.to_iter_dataset(),
            ram_budget_mb=1024,
            max_workers=None,
            max_buffer_size=None,
        )
    else:
        config = grain.experimental.PerformanceConfig(
            multiprocessing_options=grain.MultiprocessingOptions(num_workers=32, per_worker_buffer_size=1),
            read_options=grain.ReadOptions(num_threads=16, prefetch_buffer_size=500),
        )

    dataset = (
        dataset.to_iter_dataset(
            config.read_options,
        )
        .batch(batch_size, drop_remainder=True)
    )

    return dataset
