from __future__ import annotations

import cloudpickle
import chex
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from flax import nnx
import grain
import jax
import jax.numpy as jnp
import numpy as np
import optax
from ml_collections import ConfigDict

from examples.utils.training import save_model_pickle
from gukno.training.loop import initialize_model_parameters, train_experiment
from gukno.utils.checkpointing import (
    init_checkpoint_manager,
    load_checkpoint,
    replace_checked,
    save_checkpoint,
)
from gukno.utils.optimizers import create_optimizer
from gukno.utils.train_eval_fns import get_train_eval


class _ScalarModel(nnx.Module):
    def __init__(self, value: float = 1.0):
        self.value = nnx.Param(jnp.asarray(value, dtype=jnp.float32))

    def __call__(self, x):
        return self.value[...] * x


class _PartitionedComplexModel(nnx.Module):
    def __init__(self):
        self.hidden_layers = nnx.Linear(
            2,
            2,
            param_dtype=jnp.complex64,
            rngs=nnx.Rngs(3),
        )
        self.stiefel = nnx.Param(
            jnp.eye(2, dtype=jnp.complex64)
        )
        self.scale = nnx.Param(jnp.asarray(1.0, dtype=jnp.float32))


def _create_optimizer(model):
    schedule = optax.cosine_decay_schedule(
        init_value=0.05,
        decay_steps=100,
        alpha=0.01,
    )
    return nnx.Optimizer(model, optax.adam(schedule), wrt=nnx.Param)


def _update(model, optimizer, target: float):
    grads = nnx.grad(
        lambda m: jnp.square(m.value[...] - jnp.asarray(target))
    )(model)
    optimizer.update(model, grads)


def _partitioned_optimizer(model):
    config = SimpleNamespace(
        optimizer="muon",
        learning_rate=1e-3,
        stiefel_learning_rate=1e-4,
        conjugate_gradients=True,
        stiefel_conjugate_gradients=True,
        stiefel_lam=0.5,
        stiefel_find_root=False,
        lr_schedule="cosine",
        warmup_steps=0,
        max_norm=1.0,
        grad_accum_steps=1,
    )
    arch = SimpleNamespace(stiefel_method="muon")
    return create_optimizer(config, model, arch)


def _partitioned_update(model, optimizer):
    grads = jax.tree.map(
        lambda value: jnp.full_like(
            value,
            0.01 + 0.02j if jnp.iscomplexobj(value) else 0.01,
        ),
        nnx.state(model, nnx.Param),
    )
    optimizer.update(model, grads)


def _iterator():
    return iter(
        grain.MapDataset.source(list(range(64)))
        .repeat()
        .shuffle(seed=17)
        .to_iter_dataset()
    )


def _training_config(*, num_steps: int, load: bool, checkpoint: bool):
    return ConfigDict(
        {
            "seed": 0,
            "num_steps": num_steps,
            "training": {"log_every_steps": 1000},
            "optim": {
                "optimizer": "adam",
                "learning_rate": 0.05,
                "conjugate_gradients": True,
                "lr_schedule": "cosine",
                "warmup_steps": 0,
                "max_norm": None,
                "grad_accum_steps": 2,
            },
            "arch": {},
            "loss_fn": {},
            "checkpointing": {"enabled": checkpoint, "load": load},
            "progress_bar": {"enabled": False, "type": "tqdm"},
            "wandb": {"enabled": False},
        }
    )


def _training_dataloaders(config):
    del config
    train = (
        grain.MapDataset.source(list(range(64)))
        .repeat()
        .shuffle(seed=17)
        .to_iter_dataset()
    )
    validation = grain.MapDataset.source([0.0]).to_iter_dataset()
    return train, validation


def _training_loss(model, batch, rng):
    target = jnp.asarray(batch, dtype=jnp.float32)
    target = target + 0.1 * jax.random.normal(rng(), ())
    loss = jnp.square(model.value[...] - target)
    return loss, ({"prediction": loss}, {"total_loss": loss})


_training_loss.metrics = ("total_loss",)


def _get_training_loss(config):
    del config
    return _training_loss


_VALIDATION_TARGET = 1.2


def _past_best_loss(model, batch, rng):
    # Training (integer batches) pulls the value far past the validation optimum
    # (float batches), so the best validation score comes early.
    del rng
    is_validation = jnp.asarray(batch).dtype == jnp.float32
    target = _VALIDATION_TARGET if is_validation else 50.0
    loss = jnp.square(model.value[...] - target)
    return loss, ({"prediction": loss}, {"total_loss": loss})


_past_best_loss.metrics = ("total_loss",)


def _train_past_best(directory, num_steps, early_stopping):
    chex.clear_trace_counter()
    config = _training_config(num_steps=num_steps, load=True, checkpoint=True)
    config.optim.grad_accum_steps = 1
    config.training.log_every_steps = 2
    config.training.early_stopping_enabled = early_stopping
    saved = []
    train_experiment(
        config,
        checkpoint_dir=directory,
        run_name="past-best",
        create_model_fn=lambda arch: _ScalarModel(),
        create_dataloaders_fn=_training_dataloaders,
        get_loss_fn=lambda config: _past_best_loss,
        # Serialising reads the arrays, which fails if they were donated.
        training_complete_fn=lambda model, run_name: saved.append(
            float(np.asarray(model.value[...]))
        ),
    )
    return saved[0]


def _assert_tree_equal(testcase, left, right):
    left_leaves, left_treedef = jax.tree.flatten(left)
    right_leaves, right_treedef = jax.tree.flatten(right)
    testcase.assertEqual(left_treedef, right_treedef)
    testcase.assertEqual(len(left_leaves), len(right_leaves))
    for actual, expected in zip(left_leaves, right_leaves, strict=True):
        np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


class CheckpointRoundTripTest(unittest.TestCase):
    def test_parameter_only_warm_start_loads_pickled_model(self):
        with TemporaryDirectory() as directory:
            model_path = Path(directory) / "source.pkl"
            source = _ScalarModel(9.0)
            save_model_pickle(source, model_path)

            target = _ScalarModel(1.0)
            initialize_model_parameters(target, model_path)

            self.assertEqual(float(target.value[...]), 9.0)

    def test_parameter_only_warm_start_rejects_incompatible_model(self):
        with TemporaryDirectory() as directory:
            model_path = Path(directory) / "source.pkl"
            source = _PartitionedComplexModel()
            save_model_pickle(source, model_path)

            with self.assertRaisesRegex(ValueError, "incompatible"):
                initialize_model_parameters(_ScalarModel(), model_path)

    def test_async_checkpoint_survives_immediate_donating_train_step(self):
        with TemporaryDirectory() as directory:
            manager, _, _ = init_checkpoint_manager(
                absolute_path=directory,
                run_name="donated-update-snapshot",
                save_interval_steps=100,
            )
            model = _ScalarModel()
            optimizer = _create_optimizer(model)
            metrics = nnx.MultiMetric(
                total_loss=nnx.metrics.Average("total_loss")
            )
            grad_norm = nnx.metrics.Average("grad_norm")
            train_step, _ = get_train_eval(_training_loss)
            rng = nnx.Rngs(0)

            train_step(
                model,
                optimizer,
                metrics,
                grad_norm,
                rng,
                batch=jnp.asarray(2.0),
            )
            expected_model = jax.tree.map(
                np.asarray,
                nnx.to_pure_dict(nnx.state(model)),
            )
            expected_optimizer = jax.tree.map(
                np.asarray,
                nnx.to_pure_dict(nnx.state(optimizer)),
            )

            response = save_checkpoint(
                manager,
                model,
                optimizer,
                step=100,
            )
            # This update donates the live model/optimizer buffers while the
            # checkpoint is committing in the background.
            train_step(
                model,
                optimizer,
                metrics,
                grad_norm,
                rng,
                batch=jnp.asarray(3.0),
            )
            response.result()

            restored_model, restored_optimizer, _, _ = load_checkpoint(
                manager,
                _ScalarModel,
                _create_optimizer,
            )
            _assert_tree_equal(
                self,
                nnx.to_pure_dict(nnx.state(restored_model)),
                expected_model,
            )
            _assert_tree_equal(
                self,
                nnx.to_pure_dict(nnx.state(restored_optimizer)),
                expected_optimizer,
            )
            manager.close()

    def test_final_model_is_saved_before_validation_failure(self):
        with TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.pkl"

            def fail_validation(model, *, aggregate_values):
                del model, aggregate_values
                raise RuntimeError("simulated validation failure")

            chex.clear_trace_counter()
            with self.assertRaisesRegex(RuntimeError, "validation failure"):
                train_experiment(
                    _training_config(
                        num_steps=1,
                        load=False,
                        checkpoint=True,
                    ),
                    checkpoint_dir=directory,
                    run_name="validation-failure",
                    create_model_fn=lambda arch: _ScalarModel(),
                    create_dataloaders_fn=_training_dataloaders,
                    get_loss_fn=_get_training_loss,
                    validation_eval_fn=fail_validation,
                    training_complete_fn=lambda model, run_name: (
                        save_model_pickle(model, model_path)
                    ),
                )

            self.assertTrue(model_path.is_file())
            self.assertTrue(
                (Path(directory) / "validation-failure" / "1").is_dir()
            )
            with model_path.open("rb") as file:
                restored = cloudpickle.load(file)
            self.assertNotEqual(float(restored.value[...]), 1.0)

    def test_training_loop_forces_final_checkpoint_and_resumes_exactly(self):
        with TemporaryDirectory() as directory:
            chex.clear_trace_counter()
            first_model, _ = train_experiment(
                _training_config(num_steps=3, load=False, checkpoint=True),
                checkpoint_dir=directory,
                run_name="split-training",
                create_model_fn=lambda arch: _ScalarModel(),
                create_dataloaders_fn=_training_dataloaders,
                get_loss_fn=_get_training_loss,
            )
            self.assertTrue(
                (Path(directory) / "split-training" / "3").is_dir()
            )

            chex.clear_trace_counter()
            resumed_model, _ = train_experiment(
                _training_config(num_steps=5, load=True, checkpoint=True),
                checkpoint_dir=directory,
                run_name="split-training",
                create_model_fn=lambda arch: _ScalarModel(),
                create_dataloaders_fn=_training_dataloaders,
                get_loss_fn=_get_training_loss,
            )
            self.assertTrue(
                (Path(directory) / "split-training" / "5").is_dir()
            )

            completed_model, _ = train_experiment(
                _training_config(num_steps=5, load=True, checkpoint=True),
                checkpoint_dir=directory,
                run_name="split-training",
                create_model_fn=lambda arch: _ScalarModel(),
                create_dataloaders_fn=_training_dataloaders,
                get_loss_fn=_get_training_loss,
            )
            _assert_tree_equal(
                self,
                nnx.to_pure_dict(nnx.state(completed_model)),
                nnx.to_pure_dict(nnx.state(resumed_model)),
            )

            chex.clear_trace_counter()
            uninterrupted_model, _ = train_experiment(
                _training_config(num_steps=5, load=False, checkpoint=False),
                checkpoint_dir=directory,
                run_name="uninterrupted",
                create_model_fn=lambda arch: _ScalarModel(),
                create_dataloaders_fn=_training_dataloaders,
                get_loss_fn=_get_training_loss,
            )
            _assert_tree_equal(
                self,
                nnx.to_pure_dict(nnx.state(resumed_model)),
                nnx.to_pure_dict(nnx.state(uninterrupted_model)),
            )
            self.assertNotEqual(
                float(first_model.value[...]),
                float(resumed_model.value[...]),
            )

    def test_model_optimizer_schedule_and_iterator_resume_exactly(self):
        with TemporaryDirectory() as directory:
            manager, _, _ = init_checkpoint_manager(
                absolute_path=directory,
                run_name="roundtrip",
                save_interval_steps=100,
            )
            model = _ScalarModel()
            optimizer = _create_optimizer(model)
            iterator = _iterator()

            for _ in range(7):
                _update(model, optimizer, float(next(iterator)))

            response = save_checkpoint(
                manager,
                model,
                optimizer,
                step=100,
                dataloader_iter=iterator,
            )
            response.result()

            expected_batch = next(iterator)
            _update(model, optimizer, float(expected_batch))
            expected_model_state = nnx.to_pure_dict(nnx.state(model))
            expected_optimizer_state = nnx.to_pure_dict(nnx.state(optimizer))

            restored_iterator = _iterator()
            (
                restored_model,
                restored_optimizer,
                restored_step,
                restored_iterator,
            ) = load_checkpoint(
                manager,
                _ScalarModel,
                _create_optimizer,
                dataloader_iter=restored_iterator,
            )

            self.assertEqual(restored_step, 100)
            restored_batch = next(restored_iterator)
            self.assertEqual(restored_batch, expected_batch)
            _update(restored_model, restored_optimizer, float(restored_batch))

            _assert_tree_equal(
                self,
                nnx.to_pure_dict(nnx.state(restored_model)),
                expected_model_state,
            )
            _assert_tree_equal(
                self,
                nnx.to_pure_dict(nnx.state(restored_optimizer)),
                expected_optimizer_state,
            )
            restored_iterator.close()
            iterator.close()
            manager.close()

    def test_partitioned_muon_stiefel_and_ema_resume_exactly(self):
        with TemporaryDirectory() as directory:
            manager, _, _ = init_checkpoint_manager(
                absolute_path=directory,
                run_name="partitioned-optimizer",
                save_interval_steps=100,
            )
            model = _PartitionedComplexModel()
            optimizer = _partitioned_optimizer(model)
            ema = nnx.EMA(model, decay=0.9, only=nnx.Param)
            for _ in range(3):
                _partitioned_update(model, optimizer)
                ema.update(model)

            response = save_checkpoint(
                manager,
                model,
                optimizer,
                step=100,
                ema=ema,
            )
            response.result()

            _partitioned_update(model, optimizer)
            ema.update(model)
            expected_model = nnx.to_pure_dict(nnx.state(model))
            expected_optimizer = nnx.to_pure_dict(nnx.state(optimizer))
            expected_ema = nnx.to_pure_dict(nnx.state(ema))

            (
                restored_model,
                restored_optimizer,
                restored_ema,
                restored_step,
                _,
            ) = load_checkpoint(
                manager,
                _PartitionedComplexModel,
                _partitioned_optimizer,
                create_ema=lambda restored_model: nnx.EMA(
                    restored_model,
                    decay=0.9,
                    only=nnx.Param,
                ),
            )
            self.assertEqual(restored_step, 100)
            _partitioned_update(restored_model, restored_optimizer)
            restored_ema.update(restored_model)

            _assert_tree_equal(
                self,
                nnx.to_pure_dict(nnx.state(restored_model)),
                expected_model,
            )
            _assert_tree_equal(
                self,
                nnx.to_pure_dict(nnx.state(restored_optimizer)),
                expected_optimizer,
            )
            _assert_tree_equal(
                self,
                nnx.to_pure_dict(nnx.state(restored_ema)),
                expected_ema,
            )
            manager.close()

    def test_async_save_captures_iterator_at_call_time(self):
        with TemporaryDirectory() as directory:
            manager, _, _ = init_checkpoint_manager(
                absolute_path=directory,
                run_name="iterator-snapshot",
                save_interval_steps=100,
            )
            model = _ScalarModel()
            optimizer = _create_optimizer(model)
            iterator = _iterator()
            for _ in range(5):
                next(iterator)

            response = save_checkpoint(
                manager,
                model,
                optimizer,
                step=100,
                dataloader_iter=iterator,
            )
            expected_next = next(iterator)
            for _ in range(10):
                next(iterator)
            response.result()

            restored_iterator = _iterator()
            *_, restored_iterator = load_checkpoint(
                manager,
                _ScalarModel,
                _create_optimizer,
                dataloader_iter=restored_iterator,
            )
            self.assertEqual(next(restored_iterator), expected_next)
            restored_iterator.close()
            iterator.close()
            manager.close()

    def test_requested_checkpoint_step_is_honored(self):
        with TemporaryDirectory() as directory:
            manager, _, _ = init_checkpoint_manager(
                absolute_path=directory,
                run_name="selected-step",
                save_interval_steps=100,
            )
            model = _ScalarModel()
            optimizer = _create_optimizer(model)

            _update(model, optimizer, 2.0)
            response = save_checkpoint(manager, model, optimizer, step=100)
            response.result()
            state_at_100 = nnx.to_pure_dict(nnx.state(model))

            _update(model, optimizer, 3.0)
            response = save_checkpoint(manager, model, optimizer, step=200)
            response.result()

            restored_model, _, restored_step, _ = load_checkpoint(
                manager,
                _ScalarModel,
                _create_optimizer,
                step=100,
            )
            self.assertEqual(restored_step, 100)
            _assert_tree_equal(
                self,
                nnx.to_pure_dict(nnx.state(restored_model)),
                state_at_100,
            )
            manager.close()

    def test_cloudpickle_round_trip_preserves_model_state_and_output(self):
        model = _ScalarModel(value=2.5)
        x = jnp.asarray([1.0, -3.0, 4.0])
        expected = model(x)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.pkl"
            save_model_pickle(model, path)
            with path.open("rb") as file:
                restored = cloudpickle.load(file)

        _assert_tree_equal(
            self,
            nnx.to_pure_dict(nnx.state(restored)),
            nnx.to_pure_dict(nnx.state(model)),
        )
        np.testing.assert_array_equal(np.asarray(restored(x)), np.asarray(expected))

    def test_cloudpickle_failure_does_not_replace_valid_model(self):
        original = _ScalarModel(value=2.5)
        replacement = _ScalarModel(value=9.0)

        def failing_dump(model, file):
            del model
            file.write(b"incomplete")
            raise RuntimeError("simulated cloudpickle failure")

        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.pkl"
            save_model_pickle(original, path)
            with (
                patch(
                    "examples.utils.training.cloudpickle.dump",
                    side_effect=failing_dump,
                ),
                self.assertRaisesRegex(RuntimeError, "simulated"),
            ):
                save_model_pickle(replacement, path)

            with path.open("rb") as file:
                restored = cloudpickle.load(file)
            self.assertEqual(float(restored.value[...]), 2.5)
            self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    def test_best_model_before_the_last_step_survives_training_and_reruns(self):
        for early_stopping in (False, True):
            with self.subTest(early_stopping=early_stopping):
                with TemporaryDirectory() as directory:
                    first = _train_past_best(directory, 8, early_stopping)
                    self.assertAlmostEqual(first, _VALIDATION_TARGET, delta=0.1)
                    # Repeating a finished command must keep the same artifact.
                    again = _train_past_best(directory, 8, early_stopping)
                    self.assertEqual(again, first)
                    # So must continuing the run further from the optimum.
                    extended = _train_past_best(directory, 12, early_stopping)
                    self.assertEqual(extended, first)

    def test_resume_refuses_changed_fixed_settings_only(self):
        def train(directory, config):
            chex.clear_trace_counter()
            train_experiment(
                config,
                checkpoint_dir=directory,
                run_name="guarded",
                create_model_fn=lambda arch: _ScalarModel(),
                create_dataloaders_fn=_training_dataloaders,
                get_loss_fn=_get_training_loss,
            )

        with TemporaryDirectory() as directory:
            train(directory, _training_config(num_steps=1, load=True, checkpoint=True))
            changed = _training_config(num_steps=2, load=True, checkpoint=True)
            changed.optim.learning_rate = 0.5
            with self.assertRaisesRegex(ValueError, "optim.learning_rate"):
                train(directory, changed)
            # A longer run with a different logging interval is allowed.
            allowed = _training_config(num_steps=2, load=True, checkpoint=True)
            allowed.training.log_every_steps = 500
            train(directory, allowed)
            self.assertTrue((Path(directory) / "guarded" / "2").is_dir())

    def test_only_the_two_latest_checkpoints_are_kept(self):
        with TemporaryDirectory() as directory:
            manager, _, _ = init_checkpoint_manager(
                absolute_path=directory,
                run_name="retention",
                save_interval_steps=10,
            )
            model = _ScalarModel()
            optimizer = _create_optimizer(model)
            for step in (10, 20, 30, 40):
                save_checkpoint(manager, model, optimizer, step=step).result()
            self.assertEqual(
                sorted(int(item.step) for item in manager.checkpoints), [30, 40]
            )
            manager.close()

    def test_restore_rejects_missing_entries_and_wrong_shapes(self):
        class _Pair(nnx.Module):
            def __init__(self, size):
                self.a = nnx.Param(jnp.zeros(size))
                self.b = nnx.Param(jnp.zeros(2))

        with self.assertRaisesRegex(ValueError, "lacks"):
            replace_checked(
                nnx.state(_Pair(3)), {"a": jnp.ones(3)}, name="model"
            )
        with self.assertRaisesRegex(ValueError, "shape"):
            replace_checked(
                nnx.state(_Pair(3)),
                {"a": jnp.ones(5), "b": jnp.ones(2)},
                name="model",
            )


if __name__ == "__main__":
    unittest.main()
