import grain
import numpy as np
import glob
from safetensors.numpy import load

def decode(data: bytes, temporal_skips=1):
    return load(data)["data"][::temporal_skips]

def random_trajectory(u, rng, steps=8):
    max_t_idx = u.shape[0] - steps - 1
    t0_idx = rng.integers(0, max_t_idx, endpoint=True)
    traj = u[t0_idx:t0_idx + steps + 1]
    return traj

def add_noise(traj, rng, noise):
    traj = traj + rng.normal(0.0, np.sqrt(noise), size=traj.shape).astype(traj.dtype)
    return traj

def split_fn(traj, spatial_skips=1):#, rng=None, noise=0.0):
    traj = np.ascontiguousarray(np.expand_dims(traj[:, ::spatial_skips], -1), dtype=np.float32)
    return traj[0], traj[1:]

def get_dataloaders(
    split: str = "train",
    name : str = "kdv",
    autotune: bool = True,
    batch_size: int = 32,
    steps: int | str = 8,
    spatial_skips: int = 1,
    temporal_skips: int = 1,
    noise: float = 0.0,
) -> grain.IterDataset:
    shard_pattern = f"data/{name}/{split}*.array_record"
    shard_paths = sorted(glob.glob(shard_pattern))
    if not shard_paths:
        raise FileNotFoundError(f"No shards found for split '{split}' with pattern '{shard_pattern}'.")

    # Only use train samples (first TRAIN_SIZE)
    source = grain.sources.ArrayRecordDataSource(shard_paths)
    dataset = grain.MapDataset.source(source).seed(42)

    if split == "train":
        dataset = dataset.repeat().shuffle()

    dataset = (
        dataset
        .map(lambda u: decode(u, temporal_skips=temporal_skips))
    )
    if steps != "all":
        dataset = (
            dataset
            .random_map(
                lambda u, rng: random_trajectory(
                    u, rng, steps=steps
                )
            )
        )
    if split == "train" and noise > 0:
        dataset = dataset.random_map(lambda traj, rng: add_noise(traj, rng, noise))
    dataset = dataset.map(lambda traj: split_fn(traj, spatial_skips=spatial_skips))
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
        #.mp_prefetch(
        #    config.multiprocessing_options,
        #)
    )
    return dataset
