import grain
import numpy as np
from safetensors.numpy import load
import glob

# ── Dataset constants ──
TEMPORAL_SKIPS = 1
SPATIAL_SKIPS = 1

def decode(data: bytes, temporal_skips=TEMPORAL_SKIPS):
    # NLS shards store real/imag parts separately.
    tensors = load(data)
    u = tensors["data_real"] + 1j * tensors["data_imag"]
    return u[::temporal_skips]

def random_trajectory(u, rng, steps=8):
    max_t_idx = u.shape[0] - steps - 1
    t0_idx = rng.integers(0, max_t_idx, endpoint=True)
    traj = u[t0_idx:t0_idx + steps + 1]
    return traj

def split_fn(traj, spatial_skips=SPATIAL_SKIPS, rng=None, noise=0.0):
    traj = np.ascontiguousarray(np.expand_dims(traj[:, ::spatial_skips], -1))
    if noise > 0:
        scale = np.sqrt(noise)
        noise_real = rng.normal(0.0, scale, size=traj.shape)
        noise_imag = rng.normal(0.0, scale, size=traj.shape)
        traj = traj + (noise_real + 1j * noise_imag).astype(traj.dtype)
    return traj[0], traj[1:]

def get_dataloaders(
    split: str = "train",
    autotune: bool = True,
    batch_size: int = 32,
    steps: int | str = 8,
    spatial_skips: int = SPATIAL_SKIPS,
    temporal_skips: int = TEMPORAL_SKIPS,
    noise: float = 0.0,
) -> grain.IterDataset:
    shard_dir = "data/nls/"
    shard_pattern = f"{shard_dir}/{split}*.array_record"
    shard_paths = sorted(glob.glob(shard_pattern))
    if not shard_paths:
        raise FileNotFoundError(f"No shards found for split '{split}' with pattern '{shard_pattern}'.")


    # Only use train samples (first TRAIN_SIZE)
    source = grain.sources.ArrayRecordDataSource(shard_paths)
    dataset = grain.MapDataset.source(source).seed(42)

    if split == "train":
        dataset = dataset.repeat().shuffle()

    dataset = dataset.map(lambda u: decode(u, temporal_skips=temporal_skips))
    if steps != "all":
        dataset = dataset.random_map(
            lambda u, rng: random_trajectory(
                u, rng, steps=steps
            )
        )
    if split == "train" and noise > 0:
        dataset = dataset.random_map(lambda traj, rng: split_fn(traj, spatial_skips=spatial_skips, rng=rng, noise=noise))
    else:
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
    )

    return dataset
