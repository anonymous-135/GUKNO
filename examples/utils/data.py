"""Shared Grain data loading for every problem and model.

A problem only describes how to find its records and how to decode one record
into a ``(time, *space, channels)`` array. Shuffling, windowing, point sampling
and batching are the same for all problems.

Splits that fit within the cache limit are decoded once into host memory and
read without Grain reader threads. Larger splits are decoded on demand. Set
``GUKNO_DATA_CACHE_GB`` to change the limit (default 8 GB per split, 0 disables
caching).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
import glob
import json
import logging
import os
from pathlib import Path

import grain
import numpy as np
from safetensors.numpy import load

logger = logging.getLogger(__name__)

CACHE_LIMIT_ENV = "GUKNO_DATA_CACHE_GB"
DEFAULT_CACHE_LIMIT_GB = 8.0
# Used only for splits that are too large to cache.
ON_DEMAND_THREADS = 2
ON_DEMAND_BUFFER_SIZE = 8


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    decode: Callable[[dict, int, int], np.ndarray]
    domain: tuple[float, ...]
    spatial_skips: int = 1
    # Problems stored without per-split files select index ranges instead.
    split_slices: dict[str, slice] | None = None
    data_dir_env: str | None = None

    @property
    def data_dir(self) -> Path:
        default = Path("data") / self.name
        if self.data_dir_env is None:
            return default
        return Path(os.environ.get(self.data_dir_env, default))


def _decode_kdv(tensors, temporal_skips, spatial_skips):
    return tensors["data"][::temporal_skips, ::spatial_skips, None]


def _decode_nls(tensors, temporal_skips, spatial_skips):
    # NLS shards store real and imaginary parts separately.
    u = tensors["data_real"] + 1j * tensors["data_imag"]
    return u[::temporal_skips, ::spatial_skips, None].astype(np.complex64)


def _decode_zk(tensors, temporal_skips, spatial_skips):
    return tensors["data"][::temporal_skips, ::spatial_skips, ::spatial_skips, None]


def _decode_sw(tensors, temporal_skips, spatial_skips):
    # Already channel-last.
    return tensors["data"][::temporal_skips, ::spatial_skips, ::spatial_skips]


def _decode_ce(tensors, temporal_skips, spatial_skips):
    # Stored channel-first; only the first four channels are state variables.
    u = tensors["data"][::temporal_skips, :4, ::spatial_skips, ::spatial_skips]
    return np.moveaxis(u, 1, -1)


DATASETS = {
    spec.name: spec
    for spec in (
        DatasetSpec("kdv", _decode_kdv, domain=(20.0,)),
        DatasetSpec("nls", _decode_nls, domain=(2 * np.pi,)),
        DatasetSpec(
            "zk",
            _decode_zk,
            domain=(20.0, 20.0),
            data_dir_env="GUKNO_ZK_DATA_DIR",
        ),
        DatasetSpec(
            "sw",
            _decode_sw,
            domain=(5.0, 5.0),
            spatial_skips=2,
            split_slices={
                "train": slice(0, 700),
                "validation": slice(700, 850),
                "test": slice(850, None),
            },
        ),
        DatasetSpec(
            "ce",
            _decode_ce,
            domain=(1.0, 1.0),
            spatial_skips=2,
            split_slices={
                "train": slice(0, 9640),
                "validation": slice(9640, 9760),
                "test": slice(9760, None),
            },
        ),
    )
}


class _Records:
    """Decode ArrayRecord entries on demand."""

    def __init__(self, paths, indices, decode):
        self._source = grain.sources.ArrayRecordDataSource(list(paths))
        self._indices = indices
        self._decode = decode

    def __len__(self):
        return len(self._indices)

    def __getitem__(self, index):
        return self._decode(load(self._source[self._indices[index]]))


@lru_cache(maxsize=None)
def _load_into_memory(paths, indices, decode_key, file_versions):
    """Decode a split once per process; the arguments form the cache key."""
    del file_versions  # Only there to invalidate the cache when files change.
    problem, temporal_skips, spatial_skips = decode_key
    spec = DATASETS[problem]
    records = _Records(
        paths,
        indices,
        lambda tensors: spec.decode(tensors, temporal_skips, spatial_skips),
    )
    first = records[0]
    data = np.empty((len(records), *first.shape), dtype=first.dtype)
    data[0] = first
    for index in range(1, len(records)):
        data[index] = records[index]
    # Loaders hand out views, so protect the shared array from modification.
    data.flags.writeable = False
    return data


def load_trajectories(
    problem: str,
    split: str,
    *,
    spatial_skips: int | None = None,
    temporal_skips: int = 1,
):
    """Return ``(trajectories, in_memory)`` for one split.

    ``trajectories`` is indexable and yields ``(time, *space, channels)``.
    """
    spec = DATASETS[problem]
    spatial_skips = spec.spatial_skips if spatial_skips is None else spatial_skips

    if spec.split_slices is None:
        pattern = str(spec.data_dir / f"{split}*.array_record")
    else:
        if split not in spec.split_slices:
            raise ValueError(f"Unknown split for {problem}: {split}")
        pattern = str(spec.data_dir / "*.array_record")
    paths = tuple(os.path.abspath(path) for path in sorted(glob.glob(pattern)))
    if not paths:
        raise FileNotFoundError(
            f"No shards found for split '{split}' with pattern '{pattern}'."
        )

    num_records = len(grain.sources.ArrayRecordDataSource(list(paths)))
    selection = range(num_records)
    if spec.split_slices is not None:
        selection = selection[spec.split_slices[split]]
    if len(selection) == 0:
        raise ValueError(f"Split '{split}' of {problem} contains no records.")

    records = _Records(
        paths,
        selection,
        lambda tensors: spec.decode(tensors, temporal_skips, spatial_skips),
    )
    limit = float(os.environ.get(CACHE_LIMIT_ENV, DEFAULT_CACHE_LIMIT_GB)) * 1e9
    size = records[0].nbytes * len(records)
    if size > limit:
        return records, False

    logger.info(
        "Using %.2f GB of host memory for %s/%s.", size / 1e9, problem, split
    )
    file_versions = tuple(
        (os.stat(path).st_mtime_ns, os.stat(path).st_size) for path in paths
    )
    data = _load_into_memory(
        paths,
        selection,
        (problem, temporal_skips, spatial_skips),
        file_versions,
    )
    return data, True


def _indexed_dataset(
    trajectories,
    *,
    split: str,
    seed: int,
    repeat: bool | None = None,
    shuffle: bool | None = None,
):
    """Index the trajectories; by default only training repeats and shuffles."""
    repeat = split == "train" if repeat is None else repeat
    shuffle = split == "train" if shuffle is None else shuffle
    dataset = grain.MapDataset.range(len(trajectories)).seed(seed)
    # Shuffle before repeating, so each epoch visits every trajectory once.
    if shuffle:
        dataset = dataset.shuffle()
    if repeat:
        dataset = dataset.repeat()
    return dataset.map(lambda index: trajectories[index])


def _batched(dataset, *, in_memory: bool, batch_size: int, drop_remainder: bool):
    if in_memory:
        read_options = grain.ReadOptions(num_threads=0)
    else:
        read_options = grain.ReadOptions(
            num_threads=ON_DEMAND_THREADS,
            prefetch_buffer_size=ON_DEMAND_BUFFER_SIZE,
        )
    return dataset.to_iter_dataset(read_options).batch(
        batch_size, drop_remainder=drop_remainder
    )


def _add_noise(u, rng, variance):
    scale = np.sqrt(variance)
    noise = rng.normal(0.0, scale, size=u.shape)
    if np.iscomplexobj(u):
        noise = noise + 1j * rng.normal(0.0, scale, size=u.shape)
    return u + noise.astype(u.dtype)


def _random_window(trajectory, rng, steps):
    last_start = trajectory.shape[0] - steps - 1
    if last_start < 0:
        raise ValueError(
            f"Cannot take {steps} steps from a trajectory with "
            f"{trajectory.shape[0]} time points."
        )
    start = rng.integers(0, last_start, endpoint=True)
    return trajectory[start : start + steps + 1]


def _split_initial_state(trajectory):
    return trajectory[0], trajectory[1:]


def trajectory_loader(
    problem: str,
    /,
    split: str = "train",
    batch_size: int = 32,
    steps: int | str = 8,
    spatial_skips: int | None = None,
    temporal_skips: int = 1,
    noise: float = 0.0,
    seed: int = 0,
    drop_remainder: bool = True,
    repeat: bool | None = None,
    shuffle: bool | None = None,
) -> grain.IterDataset:
    """Batches of ``(u0, u_trajectory)``.

    ``steps`` is the length of a random window, or ``"all"`` for whole
    trajectories. ``noise`` is a variance and applies to training data only.
    """
    trajectories, in_memory = load_trajectories(
        problem,
        split,
        spatial_skips=spatial_skips,
        temporal_skips=temporal_skips,
    )
    dataset = _indexed_dataset(
        trajectories, split=split, seed=seed, repeat=repeat, shuffle=shuffle
    )
    if steps != "all":
        dataset = dataset.random_map(lambda u, rng: _random_window(u, rng, steps))
    if split == "train" and noise > 0:
        dataset = dataset.random_map(lambda u, rng: _add_noise(u, rng, noise))
    dataset = dataset.map(_split_initial_state)
    return _batched(
        dataset,
        in_memory=in_memory,
        batch_size=batch_size,
        drop_remainder=drop_remainder,
    )


def _end_time(spec: DatasetSpec, split: str) -> float:
    metadata_path = spec.data_dir / f"{split}_metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if "stored_dt" in metadata and metadata.get("stored_shape"):
            return float(metadata["stored_dt"]) * (
                int(metadata["stored_shape"][0]) - 1
            )
        return float(metadata["time_end"]) - float(metadata["time_start"])
    return 50.0 if split == "long_test" else 1.0


def point_loader(
    problem: str,
    /,
    split: str = "train",
    batch_size: int = 32,
    num_points: int = 200,
    spatial_skips: int | None = None,
    temporal_skips: int = 1,
    noise: float = 0.0,
    seed: int = 0,
    drop_remainder: bool = True,
    window_steps: int = 0,
    rollout_steps: int = 0,
) -> grain.IterDataset:
    """Batches of ``(u0, values, t, x)`` at random space-time points (ENO).

    Complex fields are returned as real and imaginary channels. With
    ``window_steps > 0`` every sample draws its own start index ``s``: ``u0`` is
    the state at ``s``, the points lie in the ``window_steps`` stored steps that
    follow (both ends included), and ``t`` is measured from ``s``. Otherwise
    ``u0`` is the first state and the points cover the whole trajectory.

    With ``rollout_steps > 0`` (a multiple of ``window_steps``) the sample is a
    chain of consecutive windows after ``s``: ``values``, ``t`` and ``x`` get a
    leading window axis, every window has its own ``num_points`` points, and
    ``t`` is measured from the start of the point's window. Only the first
    window includes its start, which is the end of the window before it.
    """
    spec = DATASETS[problem]
    trajectories, in_memory = load_trajectories(
        problem,
        split,
        spatial_skips=spatial_skips,
        temporal_skips=temporal_skips,
    )
    # The coordinate axes are the same for every sample, so build them once.
    num_times, *spatial_shape, _ = trajectories[0].shape
    times = np.linspace(0.0, _end_time(spec, split), num_times, dtype=np.float32)
    axes = [
        np.linspace(0.0, length, n, endpoint=False, dtype=np.float32)
        for length, n in zip(spec.domain, spatial_shape, strict=True)
    ]
    noise = noise if split == "train" else 0.0
    window_steps = int(window_steps)
    if not 0 <= window_steps < num_times:
        raise ValueError(
            f"window_steps must lie in [0, {num_times - 1}] for {problem} "
            f"({num_times} stored times), got {window_steps}."
        )
    rollout_steps = int(rollout_steps)
    if rollout_steps and (
        not window_steps
        or rollout_steps % window_steps
        or not 0 < rollout_steps < num_times
    ):
        raise ValueError(
            f"rollout_steps must be a multiple of window_steps ({window_steps}) "
            f"below {num_times}, got {rollout_steps}."
        )

    def sample_points(u, rng):
        if np.iscomplexobj(u):
            u = np.concatenate([u.real, u.imag], axis=-1)
        if rollout_steps:
            start = int(rng.integers(num_times - rollout_steps))
            num_windows = rollout_steps // window_steps
            shape = (num_windows, num_points)
            local = rng.integers(1, window_steps + 1, size=shape)
            local[0] = rng.integers(window_steps + 1, size=num_points)
            window_start = start + window_steps * np.arange(num_windows)[:, None]
            time_index = window_start + local
        else:
            shape = (num_points,)
            if window_steps:
                start = int(rng.integers(num_times - window_steps))
                time_index = start + rng.integers(window_steps + 1, size=num_points)
            else:
                start = 0
                time_index = rng.integers(num_times, size=num_points)
            window_start = start
        space_index = tuple(rng.integers(len(axis), size=shape) for axis in axes)
        u0 = u[start]
        values = u[(time_index, *space_index)]
        x = np.stack(
            [axis[index] for axis, index in zip(axes, space_index, strict=True)],
            axis=-1,
        )
        if noise > 0:
            u0 = _add_noise(u0, rng, noise)
            values = _add_noise(values, rng, noise)
        return u0, values, times[time_index] - times[window_start], x

    dataset = _indexed_dataset(trajectories, split=split, seed=seed)
    dataset = dataset.random_map(sample_points)
    return _batched(
        dataset,
        in_memory=in_memory,
        batch_size=batch_size,
        drop_remainder=drop_remainder,
    )
