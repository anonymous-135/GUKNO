import grain
import numpy as np
import glob
from safetensors.numpy import load

TEMPORAL_SKIPS = 1  # 21 -> 21 time steps (no skip)
SPATIAL_SKIPS = 2  # 128 -> 64 spatial points
TRAIN_SIZE = 9640
VAL_SIZE = 120

NUM_WORKERS = 32
PER_WORKER_BUFFER_SIZE = 1
NUM_THREADS = 16
PREFETCH_BUFFER_SIZE = 500


def decode(data: bytes, temporal_skips=TEMPORAL_SKIPS):
    return load(data)["data"][::temporal_skips]


def format_trajectory(traj, spatial_skips=SPATIAL_SKIPS):
    traj = np.ascontiguousarray(traj[:, :4, ::spatial_skips, ::spatial_skips])
    return np.moveaxis(traj, 1, -1)


def random_trajectory(u, rng, steps=8, spatial_skips=SPATIAL_SKIPS):
    max_t_idx = u.shape[0] - steps - 1
    t0_idx = rng.integers(0, max_t_idx, endpoint=True)
    traj = u[t0_idx : t0_idx + steps + 1]
    return format_trajectory(traj, spatial_skips=spatial_skips)

def split_fn(traj, rng=None, noise=0.0):
    if noise > 0:
        traj = traj + rng.normal(0.0, np.sqrt(noise), size=traj.shape).astype(traj.dtype)
    return traj[0], traj[1:]


#todo: currently does not use mp_prefetch. using multithread prefetch instead.
def get_dataloaders(
    split : str = "train",
    autotune : bool =True,
    batch_size : int = 32,
    steps : int | str = 8,
    spatial_skips : int = SPATIAL_SKIPS,
    temporal_skips : int = TEMPORAL_SKIPS,
    noise : float = 0.0,
) -> grain.IterDataset:
    shard_dir = "data/ce/"
    shard_paths = sorted(glob.glob(f"{shard_dir}/*.array_record"))

    if split == "train":
        sl = slice(0, TRAIN_SIZE)
    elif split == "validation":
        sl = slice(TRAIN_SIZE, TRAIN_SIZE + VAL_SIZE)
    elif split == "test":
        sl = slice(TRAIN_SIZE + VAL_SIZE, None)
    else:
        raise ValueError(f"Unknown split: {split}")

    # Only use train samples (first TRAIN_SIZE)
    source = grain.sources.ArrayRecordDataSource(shard_paths)
    dataset = grain.MapDataset.source(source).seed(42).slice(sl)

    if split == "train":
        dataset = dataset.repeat().shuffle()

    dataset = dataset.map(lambda u: decode(u, temporal_skips=temporal_skips))
    if steps != "all":
        dataset = dataset.random_map(
            lambda u, rng: random_trajectory(
                u, rng, steps=steps, spatial_skips=spatial_skips
            )
        )
    else:
        dataset = dataset.map(lambda u: format_trajectory(u, spatial_skips=spatial_skips))
    if split == "train" and noise > 0:
        dataset = dataset.random_map(lambda traj, rng: split_fn(traj, rng=rng, noise=noise))
    else:
        dataset = dataset.map(split_fn)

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

    dataset = (
        dataset.to_iter_dataset(
            config.read_options,
        ).batch(batch_size, drop_remainder=True)
    )

    return dataset
