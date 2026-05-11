import json
import glob
from pathlib import Path

import grain
import numpy as np
from safetensors.numpy import load


TEMPORAL_SKIPS = 1
SPATIAL_SKIPS = 1
DOMAIN = (20.0, 20.0)


def _t_end_for_split(split: str) -> float:
    metadata_path = Path("data/zk") / f"{split}_metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if "stored_dt" in metadata and metadata.get("stored_shape"):
            return float(metadata["stored_dt"]) * (int(metadata["stored_shape"][0]) - 1)
        return float(metadata["time_end"]) - float(metadata["time_start"])
    return 50.0 if split == "long_test" else 1.0


def decode(data: bytes, split: str, temporal_skips=TEMPORAL_SKIPS, spatial_skips=SPATIAL_SKIPS):
    u = load(data)["data"][::temporal_skips, ::spatial_skips, ::spatial_skips]
    t_end = _t_end_for_split(split)
    t = np.linspace(0.0, t_end, u.shape[0], endpoint=True)
    x_axes = [
        np.linspace(0.0, length, n, endpoint=False)
        for length, n in zip(DOMAIN, u.shape[1:], strict=True)
    ]
    x = np.stack(np.meshgrid(*x_axes, indexing="ij"), axis=-1)
    return u[..., None], t, x


def random_points(sample, rng, num_points=200, noise=0.0):
    u, t, x = sample

    t_idx = rng.integers(u.shape[0], size=num_points)
    i_idx = rng.integers(u.shape[1], size=num_points)
    j_idx = rng.integers(u.shape[2], size=num_points)

    u0 = u[0]
    values = u[t_idx, i_idx, j_idx]
    if noise > 0:
        scale = np.sqrt(noise)
        u0 = u0 + rng.normal(0.0, scale, size=u0.shape).astype(u0.dtype)
        values = values + rng.normal(0.0, scale, size=values.shape).astype(values.dtype)
    return u0, values, t[t_idx], x[i_idx, j_idx]


def get_dataloaders(
    split: str = "train",
    autotune: bool = True,
    batch_size: int = 32,
    num_points: int = 200,
    spatial_skips: int = SPATIAL_SKIPS,
    temporal_skips: int = TEMPORAL_SKIPS,
    noise: float = 0.0,
) -> grain.IterDataset:
    shard_pattern = f"data/zk/{split}*.array_record"
    shard_paths = sorted(glob.glob(shard_pattern))
    if not shard_paths:
        raise FileNotFoundError(f"No shards found for split '{split}' with pattern '{shard_pattern}'.")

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

    return dataset.to_iter_dataset(config.read_options).batch(batch_size, drop_remainder=True)
