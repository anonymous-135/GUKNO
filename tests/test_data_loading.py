from collections import Counter
from dataclasses import replace
import json

from array_record.python import array_record_module
import numpy as np
import pytest
from safetensors.numpy import save

from examples.utils import data

NUM_RECORDS = 10
NUM_TIMES = 12


def _write_records(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = array_record_module.ArrayRecordWriter(str(path), "group_size:1")
    for tensors in records:
        writer.write(save(tensors))
    writer.close()


def _field(record, shape):
    """Values encode record, time and position, so slicing can be checked."""
    grid = np.indices(shape)
    value = 1000.0 * record + grid[0]
    for axis, index in enumerate(grid[1:], start=1):
        value = value + 0.01**axis * index
    return np.ascontiguousarray(value, dtype=np.float32)


def _records(problem):
    out = []
    for record in range(NUM_RECORDS):
        if problem == "kdv":
            out.append({"data": _field(record, (NUM_TIMES, 8))})
        elif problem == "nls":
            u = _field(record, (NUM_TIMES, 8))
            out.append({"data_real": u, "data_imag": np.ascontiguousarray(-u)})
        else:
            out.append({"data": _field(record, (NUM_TIMES, 6, 4))})
    return out


@pytest.fixture(autouse=True)
def datasets(tmp_path, monkeypatch):
    for problem in ("kdv", "nls", "zk"):
        records = _records(problem)
        for split in ("train", "validation"):
            _write_records(
                tmp_path / "data" / problem / f"{split}_00000_of_00001.array_record",
                records,
            )
    (tmp_path / "data/kdv/train_metadata.json").write_text(
        json.dumps({"stored_dt": 0.5, "stored_shape": [NUM_TIMES, 8]})
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GUKNO_ZK_DATA_DIR", raising=False)
    monkeypatch.delenv(data.CACHE_LIMIT_ENV, raising=False)
    data._load_into_memory.cache_clear()
    return tmp_path


def _take(loader, count):
    iterator = iter(loader)
    return [next(iterator) for _ in range(count)]


@pytest.mark.parametrize(
    "problem, spatial, dtype",
    [
        ("kdv", (8,), np.float32),
        ("nls", (8,), np.complex64),
        ("zk", (6, 4), np.float32),
    ],
)
def test_trajectory_batches_are_consecutive_windows(problem, spatial, dtype):
    loader = data.trajectory_loader(problem, batch_size=4, steps=3)

    u0, trajectory = _take(loader, 1)[0]

    assert u0.shape == (4, *spatial, 1)
    assert trajectory.shape == (4, 3, *spatial, 1)
    assert u0.dtype == trajectory.dtype == dtype
    assert u0.flags.writeable
    window = np.concatenate([u0[:, None], trajectory], axis=1).real
    np.testing.assert_allclose(np.diff(window, axis=1), 1.0)


def test_every_training_epoch_visits_each_trajectory_once():
    loader = data.trajectory_loader("kdv", batch_size=NUM_RECORDS, steps=1)

    epochs = [u0[:, 0, 0] // 1000 for u0, _ in _take(loader, 4)]

    for epoch in epochs:
        assert Counter(epoch.astype(int)) == Counter(range(NUM_RECORDS))
    assert any(not np.array_equal(epochs[0], epoch) for epoch in epochs[1:])


def test_validation_is_ordered_finite_and_repeatable():
    loader = data.trajectory_loader(
        "kdv", split="validation", batch_size=4, steps=2, drop_remainder=False
    )

    first = list(iter(loader))
    second = list(iter(loader))

    assert [len(u0) for u0, _ in first] == [4, 4, 2]
    records = np.concatenate([u0[:, 0, 0] // 1000 for u0, _ in first])
    np.testing.assert_array_equal(records, np.arange(NUM_RECORDS))
    for (a, b), (c, d) in zip(first, second, strict=True):
        np.testing.assert_array_equal(a, c)
        np.testing.assert_array_equal(b, d)


def test_finite_shuffled_pass_for_calibration():
    def records(seed):
        loader = data.trajectory_loader(
            "kdv",
            batch_size=4,
            steps="all",
            seed=seed,
            repeat=False,
            shuffle=True,
            drop_remainder=False,
        )
        return np.concatenate([u0[:, 0, 0] // 1000 for u0, _ in loader]).astype(int)

    first = records(1)

    assert Counter(first) == Counter(range(NUM_RECORDS))
    assert not np.array_equal(first, np.arange(NUM_RECORDS))
    np.testing.assert_array_equal(first, records(1))


def test_whole_trajectories():
    loader = data.trajectory_loader("zk", batch_size=2, steps="all")

    u0, trajectory = _take(loader, 1)[0]

    assert trajectory.shape == (2, NUM_TIMES - 1, 6, 4, 1)


def test_too_many_steps_is_rejected():
    loader = data.trajectory_loader("kdv", batch_size=2, steps=NUM_TIMES)

    with pytest.raises(ValueError, match="Cannot take"):
        _take(loader, 1)


@pytest.mark.parametrize("factory", [data.trajectory_loader, data.point_loader])
def test_seed_controls_the_batches(factory):
    first, repeated, different = (
        _take(factory("kdv", batch_size=4, seed=seed), 3) for seed in (1, 1, 2)
    )

    for a, b in zip(first, repeated, strict=True):
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)
    assert any(
        not np.array_equal(a[1], b[1]) for a, b in zip(first, different, strict=True)
    )


@pytest.mark.parametrize("factory", [data.trajectory_loader, data.point_loader])
def test_iterator_state_resumes_the_same_batches(factory):
    loader = factory("kdv", batch_size=4, noise=0.1)
    iterator = iter(loader)
    for _ in range(3):
        next(iterator)
    state = iterator.get_state()
    expected = [next(iterator) for _ in range(3)]

    resumed = iter(loader)
    resumed.set_state(state)

    for batch in expected:
        for x, y in zip(batch, next(resumed), strict=True):
            np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("factory", [data.trajectory_loader, data.point_loader])
def test_on_demand_decoding_matches_the_memory_cache(factory, monkeypatch):
    cached = _take(factory("zk", batch_size=4, seed=3), 4)
    monkeypatch.setenv(data.CACHE_LIMIT_ENV, "0")
    assert data.load_trajectories("zk", "train")[1] is False

    on_demand = _take(factory("zk", batch_size=4, seed=3), 4)

    for a, b in zip(cached, on_demand, strict=True):
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)


def test_cache_is_shared_and_protected():
    first, in_memory = data.load_trajectories("kdv", "train")
    second, _ = data.load_trajectories("kdv", "train")

    assert in_memory
    assert first is second
    with pytest.raises(ValueError):
        first[0, 0, 0, 0] = 1.0


def test_noise_applies_to_training_only():
    for split, noisy in (("train", True), ("validation", False)):
        clean = _take(data.trajectory_loader("nls", split=split, batch_size=4), 1)[0]
        perturbed = _take(
            data.trajectory_loader("nls", split=split, batch_size=4, noise=0.04), 1
        )[0]
        assert np.array_equal(clean[0], perturbed[0]) is not noisy
        assert perturbed[0].dtype == np.complex64


@pytest.mark.parametrize(
    "problem, spatial, channels",
    [("kdv", (8,), 1), ("nls", (8,), 2), ("zk", (6, 4), 1)],
)
def test_points_agree_with_the_field(problem, spatial, channels):
    loader = data.point_loader(problem, split="validation", batch_size=3, num_points=7)

    u0, values, t, x = _take(loader, 1)[0]

    assert u0.shape == (3, *spatial, channels)
    assert values.shape == (3, 7, channels)
    assert t.shape == (3, 7)
    assert x.shape == (3, 7, len(spatial))
    spec = data.DATASETS[problem]
    # Validation has no metadata file, so times span [0, 1].
    time_index = np.rint(t * (NUM_TIMES - 1)).astype(int)
    space_index = [
        np.rint(x[..., d] / spec.domain[d] * n).astype(int)
        for d, n in enumerate(spatial)
    ]
    field, _ = data.load_trajectories(problem, "validation")
    for sample in range(3):
        expected = field[sample][
            (time_index[sample], *(index[sample] for index in space_index))
        ]
        if problem == "nls":
            expected = np.concatenate([expected.real, expected.imag], axis=-1)
        np.testing.assert_array_equal(values[sample], expected)


def test_point_times_use_the_split_metadata():
    loader = data.point_loader("kdv", batch_size=2, num_points=500)

    _, _, t, _ = _take(loader, 1)[0]

    np.testing.assert_allclose(t.max(), 0.5 * (NUM_TIMES - 1))


@pytest.mark.parametrize(
    "problem, shape, expected",
    [
        ("sw", (NUM_TIMES, 8, 8, 1), (4, 4, 1)),
        ("ce", (NUM_TIMES, 5, 8, 8), (4, 4, 4)),
    ],
)
def test_index_split_problems(datasets, monkeypatch, problem, shape, expected):
    spec = data.DATASETS[problem]
    small = {"train": slice(0, 3), "validation": slice(3, 5), "test": slice(5, None)}
    monkeypatch.setitem(
        data.DATASETS, problem, replace(spec, split_slices=small)
    )
    _write_records(
        datasets / "data" / problem / "all.array_record",
        [{"data": np.full(shape, i, dtype=np.float32)} for i in range(6)],
    )

    u0, trajectory = _take(
        data.trajectory_loader(problem, split="validation", batch_size=2, steps=2), 1
    )[0]

    assert u0.shape == (2, *expected)
    np.testing.assert_array_equal(u0.reshape(2, -1)[:, 0], [3.0, 4.0])


def test_problem_modules_use_the_shared_loader():
    from examples.kdv import dataloaders, dataloaders_eno

    assert dataloaders.get_dataloaders.func is data.trajectory_loader
    assert dataloaders_eno.get_dataloaders.func is data.point_loader
