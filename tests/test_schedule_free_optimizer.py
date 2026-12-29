from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from configs.gukno import get_config
from gukno.utils.optimizers import (
    _find_schedule_free_states,
    create_optimizer,
    get_lr_schedule,
    get_optimizer_eval_params,
)


class _TinyModel(nnx.Module):
    def __init__(self, *, direct_stiefel: bool = False):
        self.hidden_layers = nnx.Dict(
            {
                "kernel": nnx.Param(jnp.eye(4, dtype=jnp.complex64)),
                "bias": nnx.Param(jnp.ones((4,), dtype=jnp.complex64)),
            }
        )
        if direct_stiefel:
            self.stiefel = nnx.Param(jnp.eye(4, dtype=jnp.complex64))


class _AutoencoderLrModel(nnx.Module):
    def __init__(self):
        self.autoencoder = nnx.Dict(
            {"weight": nnx.Param(jnp.zeros((2,), dtype=jnp.float32))}
        )
        self.other = nnx.Param(jnp.zeros((2,), dtype=jnp.float32))


def _optim_config(*, schedule: str, grad_accum_steps: int = 1):
    return SimpleNamespace(
        optimizer=(
            "schedule_free_adamw" if schedule == "schedule_free" else "muon"
        ),
        learning_rate=1e-3,
        stiefel_learning_rate=1e-4,
        conjugate_gradients=True,
        stiefel_conjugate_gradients=True,
        lr_schedule=schedule,
        schedule_free_b1=0.9,
        schedule_free_b2=0.999,
        schedule_free_eps=1e-8,
        schedule_free_weight_decay=1e-4,
        schedule_free_weight_lr_power=2.0,
        warmup_steps=4,
        max_norm=1.0,
        grad_accum_steps=grad_accum_steps,
    )


def test_schedule_free_lr_is_linear_warmup_then_constant():
    schedule = get_lr_schedule(
        "schedule_free",
        warmup_steps=4,
        learning_rate=1.0,
    )

    np.testing.assert_allclose(
        np.asarray(schedule(jnp.arange(7))),
        np.asarray([0.0, 0.25, 0.5, 0.75, 1.0, 1.0, 1.0]),
    )


def test_uses_dedicated_schedule_free_adamw_with_internal_warmup():
    model = _TinyModel()
    original_schedule_free_adamw = optax.contrib.schedule_free_adamw

    with mock.patch(
        "gukno.utils.optimizers.optax.contrib.schedule_free_adamw",
        wraps=original_schedule_free_adamw,
    ) as schedule_free_adamw:
        optimizer = create_optimizer(
            _optim_config(schedule="schedule_free"),
            model,
            SimpleNamespace(stiefel_method="muon"),
        )

    assert schedule_free_adamw.call_args.kwargs["learning_rate"] == 1e-3
    assert schedule_free_adamw.call_args.kwargs["warmup_steps"] == 4
    assert schedule_free_adamw.call_args.kwargs["weight_decay"] == 1e-4
    assert len(_find_schedule_free_states(optimizer.opt_state)) == 1


def test_schedule_free_adamw_rejects_a_second_autoencoder_instance():
    model = _AutoencoderLrModel()
    config = _optim_config(schedule="schedule_free")
    config.autoencoder_learning_rate = 3e-4

    with np.testing.assert_raises_regex(
        ValueError,
        "single learning rate",
    ):
        create_optimizer(config, model)


def test_cosine_muon_keeps_existing_momentum_defaults():
    model = _TinyModel()
    original_muon = optax.contrib.muon

    with mock.patch(
        "gukno.utils.optimizers.optax.contrib.muon",
        wraps=original_muon,
    ) as muon:
        optimizer = create_optimizer(
            _optim_config(schedule="cosine"),
            model,
            SimpleNamespace(stiefel_method="muon"),
        )

    assert "beta" not in muon.call_args.kwargs
    assert "adam_b1" not in muon.call_args.kwargs
    assert "nesterov" not in muon.call_args.kwargs
    assert not _find_schedule_free_states(optimizer.opt_state)


def test_eval_params_average_default_branch_and_preserve_stiefel_branch():
    model = _TinyModel(direct_stiefel=True)
    optimizer = create_optimizer(
        _optim_config(schedule="schedule_free", grad_accum_steps=2),
        model,
        SimpleNamespace(stiefel_method="muon"),
    )

    for _ in range(6):
        grads = jax.tree.map(jnp.ones_like, nnx.state(model, nnx.Param))
        optimizer.update(model, grads)

    online_params = nnx.to_pure_dict(nnx.state(model, nnx.Param))
    eval_params = get_optimizer_eval_params(optimizer, model)

    assert not jnp.array_equal(
        eval_params["hidden_layers"]["kernel"],
        online_params["hidden_layers"]["kernel"],
    )
    assert jnp.array_equal(eval_params["stiefel"], online_params["stiefel"])
    assert jnp.all(jnp.isfinite(eval_params["hidden_layers"]["kernel"]))


def test_conventional_optimizer_eval_params_are_online_params():
    model = _TinyModel()
    optimizer = create_optimizer(
        _optim_config(schedule="cosine"),
        model,
        SimpleNamespace(stiefel_method="muon"),
    )

    eval_params = get_optimizer_eval_params(optimizer, model)
    online_params = nnx.to_pure_dict(nnx.state(model, nnx.Param))

    assert jax.tree.all(
        jax.tree.map(jnp.array_equal, eval_params, online_params)
    )


def test_schedule_free_model_and_optimizer_state_resume_next_update_exactly():
    model = _TinyModel(direct_stiefel=True)
    optimizer = create_optimizer(
        _optim_config(schedule="schedule_free"),
        model,
        SimpleNamespace(stiefel_method="muon"),
    )
    for _ in range(3):
        grads = jax.tree.map(jnp.ones_like, nnx.state(model, nnx.Param))
        optimizer.update(model, grads)

    saved_model = nnx.to_pure_dict(nnx.state(model))
    saved_optimizer = nnx.to_pure_dict(nnx.state(optimizer))

    restored_model = _TinyModel(direct_stiefel=True)
    restored_optimizer = create_optimizer(
        _optim_config(schedule="schedule_free"),
        restored_model,
        SimpleNamespace(stiefel_method="muon"),
    )
    restored_model_state = nnx.state(restored_model)
    restored_optimizer_state = nnx.state(restored_optimizer)
    nnx.replace_by_pure_dict(restored_model_state, saved_model)
    nnx.replace_by_pure_dict(restored_optimizer_state, saved_optimizer)
    nnx.update(restored_model, restored_model_state)
    nnx.update(restored_optimizer, restored_optimizer_state)

    expected_grads = jax.tree.map(jnp.ones_like, nnx.state(model, nnx.Param))
    restored_grads = jax.tree.map(
        jnp.ones_like,
        nnx.state(restored_model, nnx.Param),
    )
    optimizer.update(model, expected_grads)
    restored_optimizer.update(restored_model, restored_grads)

    expected_state = nnx.to_pure_dict(nnx.state(model))
    restored_state = nnx.to_pure_dict(nnx.state(restored_model))
    expected_optimizer_state = nnx.to_pure_dict(nnx.state(optimizer))
    restored_optimizer_state = nnx.to_pure_dict(nnx.state(restored_optimizer))
    assert jax.tree.all(
        jax.tree.map(jnp.array_equal, restored_state, expected_state)
    )
    assert jax.tree.all(
        jax.tree.map(
            jnp.array_equal,
            restored_optimizer_state,
            expected_optimizer_state,
        )
    )


def test_cosine_warm_restart_state_resumes_across_cycle_boundary():
    config = _optim_config(schedule="cosine_warm_restarts")
    config.cosine_restart_steps = "6,10"
    config.cosine_alpha = 1e-3
    model = _TinyModel()
    optimizer = create_optimizer(
        config,
        model,
        SimpleNamespace(stiefel_method="muon"),
    )
    for _ in range(6):
        grads = jax.tree.map(jnp.ones_like, nnx.state(model, nnx.Param))
        optimizer.update(model, grads)

    saved_model = nnx.to_pure_dict(nnx.state(model))
    saved_optimizer = nnx.to_pure_dict(nnx.state(optimizer))
    restored_model = _TinyModel()
    restored_optimizer = create_optimizer(
        config,
        restored_model,
        SimpleNamespace(stiefel_method="muon"),
    )
    restored_model_state = nnx.state(restored_model)
    restored_optimizer_state = nnx.state(restored_optimizer)
    nnx.replace_by_pure_dict(restored_model_state, saved_model)
    nnx.replace_by_pure_dict(restored_optimizer_state, saved_optimizer)
    nnx.update(restored_model, restored_model_state)
    nnx.update(restored_optimizer, restored_optimizer_state)

    optimizer.update(
        model,
        jax.tree.map(jnp.ones_like, nnx.state(model, nnx.Param)),
    )
    restored_optimizer.update(
        restored_model,
        jax.tree.map(jnp.ones_like, nnx.state(restored_model, nnx.Param)),
    )

    assert jax.tree.all(
        jax.tree.map(
            jnp.array_equal,
            nnx.to_pure_dict(nnx.state(restored_model)),
            nnx.to_pure_dict(nnx.state(model)),
        )
    )
    assert jax.tree.all(
        jax.tree.map(
            jnp.array_equal,
            nnx.to_pure_dict(nnx.state(restored_optimizer)),
            nnx.to_pure_dict(nnx.state(optimizer)),
        )
    )


def test_gukno_uses_cosine_without_dormant_schedule_free_hyperparameters():
    config = get_config()

    assert config.optim.lr_schedule == "cosine"
    assert "schedule_free_b1" not in config.optim
    assert "schedule_free_weight_lr_power" not in config.optim


def test_autoencoder_learning_rate_rescales_only_autoencoder_updates():
    model = _AutoencoderLrModel()
    config = SimpleNamespace(
        optimizer="sgd",
        learning_rate=1.0,
        autoencoder_learning_rate=0.25,
        conjugate_gradients=True,
        lr_schedule="cosine",
        warmup_steps=0,
        max_norm=None,
        grad_accum_steps=1,
    )
    optimizer = create_optimizer(config, model)
    grads = jax.tree.map(jnp.ones_like, nnx.state(model, nnx.Param))

    optimizer.update(model, grads)

    np.testing.assert_allclose(model.autoencoder["weight"].value, -0.25)
    np.testing.assert_allclose(model.other.value, -1.0)
