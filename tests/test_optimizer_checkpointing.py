"""Exact resumption of the optimizer states used by the real model configs."""

from __future__ import annotations

from tempfile import TemporaryDirectory
import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from examples.utils.model_factories import get_model_factory
from examples.utils.problem_specs import get_problem_spec
from examples.utils.training import parse_train_args, prepare_config
from gukno.utils.checkpointing import (
    _fill_none_from_template,
    init_checkpoint_manager,
    load_checkpoint,
    save_checkpoint,
)
from gukno.utils.optimizers import create_optimizer

CASES = {
    "gukno_muon": ("gukno", []),
    "gukno_muon_accumulating": ("gukno", ["--optim.grad_accum_steps", "4"]),
    "gukno_pogo": ("gukno", ["--arch.stiefel_method", "pogo"]),
    "gukno_clipped": ("gukno", ["--optim.max_norm", "1.0"]),
    "fno_muon": ("fno_stepper", ["--optim.optimizer", "muon"]),
    "fno_adamw": ("fno_stepper", []),
    "hnko": ("hnko", []),
    "eno": ("eno", []),
}


def _build(model_name, overrides):
    args, config = parse_train_args(
        ["--problem", "kdv", "--model", model_name, *overrides]
    )
    spec = get_problem_spec("kdv")
    prepare_config(config, args, spec)

    def create_model(seed=0):
        return get_model_factory(model_name)(
            spec,
            config.arch,
            rngs=nnx.Rngs(params=seed, dropout=seed + 1),
        )

    return create_model, lambda m: create_optimizer(config.optim, m, config.arch)


@nnx.jit
def _apply_gradients(model, optimizer, grads):
    # Compiled as in training. Running these optimizers eagerly compiles every
    # operation separately, which has crashed the CPU compiler.
    optimizer.update(model, grads)


def _synthetic_update(model, optimizer, index):
    """Apply random gradients, which fills the optimizer state without data."""
    leaves, treedef = jax.tree.flatten(nnx.state(model, nnx.Param))

    def gradient(position, leaf):
        real, imaginary = jax.random.normal(
            jax.random.fold_in(jax.random.key(index), position),
            (2, *leaf.shape),
        )
        value = real + 1j * imaginary if jnp.iscomplexobj(leaf) else real
        return (1e-2 * value).astype(leaf.dtype)

    grads = [gradient(i, leaf) for i, leaf in enumerate(leaves)]
    _apply_gradients(model, optimizer, jax.tree.unflatten(treedef, grads))


class OptimizerCheckpointTest(unittest.TestCase):
    def _assert_same(self, actual, expected):
        actual = jax.tree_util.tree_leaves_with_path(actual)
        expected = jax.tree_util.tree_leaves_with_path(expected)
        self.assertEqual([p for p, _ in actual], [p for p, _ in expected])
        for (path, left), (_, right) in zip(actual, expected, strict=True):
            self.assertEqual(left.dtype, right.dtype, path)
            np.testing.assert_array_equal(left, right, err_msg=str(path))

    def test_state_and_following_updates_are_restored_exactly(self):
        for name, (model_name, overrides) in CASES.items():
            with self.subTest(case=name), TemporaryDirectory() as directory:
                create_model, create_opt = _build(model_name, overrides)
                model = create_model()
                optimizer = create_opt(model)
                # Six updates leave gradient accumulation midway.
                for index in range(6):
                    _synthetic_update(model, optimizer, index)

                manager, _, _ = init_checkpoint_manager(
                    absolute_path=directory, run_name=name, save_interval_steps=1
                )
                save_checkpoint(manager, model, optimizer, step=1).result()
                restored_model, restored_optimizer, _, _ = load_checkpoint(
                    manager, lambda: create_model(seed=5), create_opt
                )
                manager.close()
                self._assert_same(
                    nnx.state(restored_optimizer), nnx.state(optimizer)
                )

                for index in range(6, 11):
                    _synthetic_update(model, optimizer, index)
                    _synthetic_update(restored_model, restored_optimizer, index)
                self._assert_same(
                    nnx.state(restored_optimizer), nnx.state(optimizer)
                )
                self._assert_same(
                    nnx.state(restored_model, nnx.Param),
                    nnx.state(model, nnx.Param),
                )

    def test_missing_optimizer_arrays_are_not_silently_reset(self):
        template = {"moment": jnp.zeros(2), "count": jnp.zeros(())}
        with self.assertRaisesRegex(ValueError, "lacks arrays"):
            _fill_none_from_template({"count": jnp.ones(())}, template)
        with self.assertRaisesRegex(ValueError, "lacks arrays"):
            _fill_none_from_template(
                {"moment": None, "count": jnp.ones(())}, template
            )


if __name__ == "__main__":
    unittest.main()
