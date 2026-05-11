import glob

import grain
import numpy as np
from safetensors.numpy import load


TEMPORAL_SKIPS = 1
SPATIAL_SKIPS = 2
TRAIN_SIZE = 9640
VAL_SIZE = 120
DOMAIN = (1.0, 1.0)

NUM_WORKERS = 32
PER_WORKER_BUFFER_SIZE = 1
NUM_THREADS = 16
PREFETCH_BUFFER_SIZE = 500


def decode(data: bytes, temporal_skips=TEMPORAL_SKIPS, spatial_skips=SPATIAL_SKIPS):
    u = load(data)["data"][::temporal_skips, :4, ::spatial_skips, ::spatial_skips]
    u = np.moveaxis(u, 1, -1)
    t = np.linspace(0.0, 1.0, u.shape[0], endpoint=True)
    x_axes = [
        np.linspace(0.0, length, n, endpoint=False)
        for length, n in zip(DOMAIN, u.shape[1:-1], strict=True)
    ]
    x = np.stack(np.meshgrid(*x_axes, indexing="ij"), axis=-1)
    return u, t, x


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


def _split_slice(split: str):
    if split == "train":
        return slice(0, TRAIN_SIZE)
    if split == "validation":
        return slice(TRAIN_SIZE, TRAIN_SIZE + VAL_SIZE)
    if split == "test":
        return slice(TRAIN_SIZE + VAL_SIZE, None)
    raise ValueError(f"Unknown split: {split}")


def get_dataloaders(
    split: str = "train",
    autotune: bool = True,
    batch_size: int = 32,
    num_points: int = 200,
    spatial_skips: int = SPATIAL_SKIPS,
    temporal_skips: int = TEMPORAL_SKIPS,
    noise: float = 0.0,
) -> grain.IterDataset:
    shard_paths = sorted(glob.glob("data/ce/*.array_record"))
    if not shard_paths:
        raise FileNotFoundError("No CE shards found with pattern 'data/ce/*.array_record'.")

    source = grain.sources.ArrayRecordDataSource(shard_paths)
    dataset = grain.MapDataset.source(source).seed(42).slice(_split_slice(split))

    if split == "train":
        dataset = dataset.repeat().shuffle()

    dataset = (
        dataset
        .map(lambda u: decode(u, temporal_skips=temporal_skips, spatial_skips=spatial_skips))
        .random_map(
            lambda u, rng: random_points(
                u, rng, num_points=num_points, noise=noise if split == "train" else 0.0
            )
        )
    )

    if autotune:
        config = grain.experimental.pick_performance_config(
            ds=dataset.to_iter_dataset().batch(batch_size, drop_remainder=True),
            ram_budget_mb=1024,
            max_workers=None,
            max_buffer_size=None,
        )
    else:
        config = grain.experimental.PerformanceConfig(
            multiprocessing_options=grain.MultiprocessingOptions(
                num_workers=NUM_WORKERS, per_worker_buffer_size=PER_WORKER_BUFFER_SIZE
            ),
            read_options=grain.ReadOptions(
                num_threads=NUM_THREADS, prefetch_buffer_size=PREFETCH_BUFFER_SIZE
            ),
        )

    return dataset.to_iter_dataset(config.read_options).batch(batch_size, drop_remainder=True)
