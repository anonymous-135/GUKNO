from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax
import jax.numpy as jnp
from flax import nnx
from ml_collections import ConfigDict
import numpy as np
import pytest

from examples.utils.training import get_loss_fn_for_model
from gukno.loss_fns.loss_fns_gukno import loss_fn_gukno
from gukno.utils.error_metrics import nmse
from gukno.utils.train_eval_fns import validate_loss_setup


class _LossModel:
    spatial_dims = 1

    def __init__(self, *, encoder_offset=0.0, reconstruction_offset=0.5):
        self.encoder_offset = encoder_offset
        self.reconstruction_offset = reconstruction_offset
        self.rollout_paths = []
        self.rollout_cut_masks = []
        self.rollout_cut_kwargs = []
        self.autoencode_calls = 0

    def rollout_with_latent(self, u_0, *, rollout_schedule, **kwargs):
        del kwargs
        path = tuple(rollout_schedule)
        self.rollout_paths.append(path)
        horizon = sum(path)
        path_scale = float(path[0])
        physical = jnp.broadcast_to(
            path_scale * u_0[:, None],
            (u_0.shape[0], horizon, *u_0.shape[1:]),
        )
        return physical, physical + 0.25

    def rollout_with_cut_mask(self, u_0, cut_after_steps, **kwargs):
        self.rollout_cut_masks.append(cut_after_steps)
        self.rollout_cut_kwargs.append(kwargs)
        horizon = cut_after_steps.shape[0]
        physical = jnp.broadcast_to(
            u_0[:, None],
            (u_0.shape[0], horizon, *u_0.shape[1:]),
        )
        return physical, physical + 0.25

    def encode(self, u, **kwargs):
        del kwargs
        return u + self.encoder_offset

    def autoencode(self, u, **kwargs):
        del kwargs
        self.autoencode_calls += 1
        return u + self.reconstruction_offset


def _config(
    *,
    total_steps=8,
    rollout_paths="",
    error_metric="mse",
    rollout_sampling_policy="fixed",
):
    return ConfigDict(
        {
            "num_steps": 5,
            "dataloader": {"num_steps": total_steps},
            "loss_fn": {
                "error_metric": error_metric,
                "backprop_steps": total_steps,
                "rollout_paths": rollout_paths,
                "rollout_sampling_policy": rollout_sampling_policy,
                "truncate_rollout_boundaries": True,
            },
        }
    )


def _weights(*, total_steps=8, include_reconstruction=False):
    paths = ((total_steps,),)
    if total_steps > 1:
        paths += ((1,) * total_steps,)
    weights = {
        name: weight
        for path in paths
        for name, weight in zip(
            _path_loss_names(path),
            (2.0, 3.0),
            strict=True,
        )
    }
    if include_reconstruction:
        weights["autoencoder_loss"] = 4.0
    return weights


def _batch(total_steps=8):
    u_0 = jnp.ones((2, 4, 1), dtype=jnp.float32)
    u_traj = jnp.full(
        (2, total_steps, 4, 1),
        2.0,
        dtype=jnp.float32,
    )
    return u_0, u_traj


def _path_loss_names(path):
    label = "x".join(str(block) for block in path)
    return (
        f"physical_prediction_loss_path_{label}",
        f"koopman_prediction_loss_path_{label}",
    )


def _expected_total(loss_terms, weights, paths, *, include_reconstruction=False):
    del paths, include_reconstruction
    return sum(weights[name] * loss_term for name, loss_term in loss_terms.items())


def test_gukno_uses_default_one_and_eight_latent_paths():
    model = _LossModel()
    loss_fn = loss_fn_gukno(_config())

    total_loss, (terms, metrics) = loss_fn(
        model,
        _batch(),
        weights=_weights(),
        ema_model=_LossModel(),
    )

    assert model.rollout_paths == [(8,), (1, 1, 1, 1, 1, 1, 1, 1)]
    expected_paths = ((8,), (1, 1, 1, 1, 1, 1, 1, 1))
    assert set(terms) == {
        name
        for path in expected_paths
        for name in _path_loss_names(path)
    }
    assert metrics == terms | {"total_loss": total_loss}
    np.testing.assert_allclose(
        total_loss,
        _expected_total(terms, _weights(), expected_paths),
    )
    assert model.autoencode_calls == 0


def test_random_rollout_samples_one_shared_path_per_batch():
    model = _LossModel()
    loss_fn = loss_fn_gukno(
        _config(rollout_sampling_policy="uniform")
    )
    weights = {
        "physical_prediction_loss_random_path": 10.0,
        "koopman_prediction_loss_random_path": 100.0,
    }
    rng = nnx.Rngs(0)

    for _ in range(2):
        total_loss, (terms, metrics) = loss_fn(
            model,
            _batch(),
            weights=weights,
            ema_model=_LossModel(),
            rng=rng,
        )

    assert loss_fn.requires_rng
    assert loss_fn.rollout_sampling_policy == "uniform"
    assert loss_fn.rollout_paths == ()
    assert set(terms) == set(weights)
    assert metrics == terms | {"total_loss": total_loss}
    assert len(model.rollout_cut_masks) == 2
    assert all(mask.shape == (8,) for mask in model.rollout_cut_masks)
    assert all(not bool(mask[-1]) for mask in model.rollout_cut_masks)
    assert not jnp.array_equal(
        model.rollout_cut_masks[0],
        model.rollout_cut_masks[1],
    )
    assert model.rollout_cut_kwargs == [
        {"truncate_rollout_boundaries": True},
        {"truncate_rollout_boundaries": True},
    ]


def test_random_plus_fixed_rollout_evaluates_both_paths_each_batch():
    model = _LossModel()
    loss_fn = loss_fn_gukno(
        _config(
            rollout_paths="8",
            rollout_sampling_policy="uniform_plus_fixed",
        )
    )
    weights = {
        "physical_prediction_loss_random_path": 5.0,
        "koopman_prediction_loss_random_path": 50.0,
        "physical_prediction_loss_path_8": 5.0,
        "koopman_prediction_loss_path_8": 50.0,
    }

    total_loss, (terms, metrics) = loss_fn(
        model,
        _batch(),
        weights=weights,
        ema_model=_LossModel(),
        rng=nnx.Rngs(0),
    )

    assert loss_fn.requires_rng
    assert loss_fn.rollout_sampling_policy == "uniform_plus_fixed"
    assert loss_fn.rollout_paths == ((8,),)
    assert model.rollout_paths == [(8,)]
    assert len(model.rollout_cut_masks) == 1
    assert set(terms) == set(weights)
    assert metrics == terms | {"total_loss": total_loss}


def test_random_plus_fixed_rollout_requires_a_fixed_path():
    with pytest.raises(ValueError, match="requires one or more fixed"):
        loss_fn_gukno(
            _config(rollout_sampling_policy="uniform_plus_fixed")
        )


def test_reconstruction_adds_only_the_autoencoder_loss():
    model = _LossModel()
    config = _config()
    config.loss_fn.include_reconstruction = True
    loss_fn = loss_fn_gukno(config)

    total_loss, (terms, metrics) = loss_fn(
        model,
        _batch(),
        weights=_weights(include_reconstruction=True),
        ema_model=_LossModel(),
    )

    expected_paths = ((8,), (1, 1, 1, 1, 1, 1, 1, 1))
    assert set(terms) == {
        *(
            name
            for path in expected_paths
            for name in _path_loss_names(path)
        ),
        "autoencoder_loss",
    }
    np.testing.assert_allclose(
        total_loss,
        _expected_total(
            terms,
            _weights(include_reconstruction=True),
            expected_paths,
            include_reconstruction=True,
        ),
    )
    np.testing.assert_allclose(
        metrics["autoencoder_loss"],
        0.25,
    )
    assert model.autoencode_calls == 1


def test_loss_weights_can_be_updated_outside_the_loss_function():
    config = _config(total_steps=2, rollout_paths="2")
    config.loss_fn.include_reconstruction = True
    loss_fn = loss_fn_gukno(config)
    model = _LossModel()
    initial_weights = {
        "physical_prediction_loss_path_2": 2.0,
        "koopman_prediction_loss_path_2": 3.0,
        "autoencoder_loss": 4.0,
    }
    updated_weights = {
        "physical_prediction_loss_path_2": 6.0,
        "koopman_prediction_loss_path_2": 7.0,
        "autoencoder_loss": 8.0,
    }

    initial_total, (terms, metrics) = loss_fn(
        model,
        _batch(total_steps=2),
        weights=initial_weights,
        ema_model=_LossModel(),
    )
    updated_total, (_, updated_metrics) = loss_fn(
        model,
        _batch(total_steps=2),
        weights=updated_weights,
        ema_model=_LossModel(),
    )

    np.testing.assert_allclose(
        initial_total,
        _expected_total(
            terms,
            initial_weights,
            ((2,),),
            include_reconstruction=True,
        ),
    )
    np.testing.assert_allclose(
        updated_total,
        _expected_total(
            terms,
            updated_weights,
            ((2,),),
            include_reconstruction=True,
        ),
    )
    assert not any("weight" in name for name in metrics)
    assert not any("weight" in name for name in updated_metrics)


def test_koopman_target_always_comes_from_the_ema_encoder():
    config = _config(total_steps=2, rollout_paths="2")
    model = _LossModel(encoder_offset=0.0)
    ema_model = _LossModel(encoder_offset=5.0)
    loss_fn = loss_fn_gukno(config)

    _, (terms, _) = loss_fn(
        model,
        _batch(total_steps=2),
        weights={
            "physical_prediction_loss_path_2": 2.0,
            "koopman_prediction_loss_path_2": 3.0,
        },
        ema_model=ema_model,
    )

    latent_prediction = 2.0 * _batch(total_steps=2)[0][:, None] + 0.25
    latent_target = _batch(total_steps=2)[1] + 5.0
    np.testing.assert_allclose(
        terms["koopman_prediction_loss_path_2"],
        jnp.mean(jnp.abs(latent_prediction - latent_target) ** 2),
    )


def test_loss_setup_requires_an_ema_target():
    loss_fn = loss_fn_gukno(_config(total_steps=2, rollout_paths="2"))

    with pytest.raises(ValueError, match="requires an EMA model"):
        validate_loss_setup(
            loss_fn,
            weights={
                "physical_prediction_loss_path_2": 2.0,
                "koopman_prediction_loss_path_2": 3.0,
            },
            ema_model=None,
        )


def test_loss_setup_validates_weight_names_once():
    loss_fn = loss_fn_gukno(_config(total_steps=2, rollout_paths="2"))

    with pytest.raises(ValueError, match=r"unexpected: \['unused'\]"):
        validate_loss_setup(
            loss_fn,
            weights={
                "physical_prediction_loss_path_2": 2.0,
                "koopman_prediction_loss_path_2": 3.0,
                "unused": 1.0,
            },
            ema_model=_LossModel(),
        )


def test_nmse_is_applied_to_physical_and_koopman_predictions():
    config = _config(
        total_steps=2,
        rollout_paths="2",
        error_metric="nmse",
    )
    model = _LossModel()
    ema_model = _LossModel(encoder_offset=0.75)
    batch = _batch(total_steps=2)
    loss_fn = loss_fn_gukno(config)

    _, (loss_terms, _) = loss_fn(
        model,
        batch,
        weights={
            "physical_prediction_loss_path_2": 2.0,
            "koopman_prediction_loss_path_2": 3.0,
        },
        ema_model=ema_model,
    )

    physical_prediction = jnp.broadcast_to(
        2.0 * batch[0][:, None],
        batch[1].shape,
    )
    latent_prediction = physical_prediction + 0.25
    latent_target = batch[1] + 0.75
    np.testing.assert_allclose(
        loss_terms["physical_prediction_loss_path_2"],
        nmse(
            physical_prediction,
            batch[1],
            axis=None,
        ),
    )
    np.testing.assert_allclose(
        loss_terms["koopman_prediction_loss_path_2"],
        nmse(
            latent_prediction,
            latent_target,
            axis=None,
        ),
    )


def test_training_dispatch_exposes_the_loss():
    assert get_loss_fn_for_model("gukno") is loss_fn_gukno
    assert loss_fn_gukno(_config()).requires_ema_model


def test_default_configs_expose_constant_weight_dictionaries():
    from configs.gukno import get_config as get_gukno_config

    gukno_loss_config = get_gukno_config().loss_fn
    assert gukno_loss_config.rollout_paths == "4,4;8"
    assert gukno_loss_config.truncate_rollout_boundaries is False
    assert dict(gukno_loss_config.weights) == {
        "physical_prediction_loss_path_4x4": 5.0,
        "physical_prediction_loss_path_8": 5.0,
        "koopman_prediction_loss_path_4x4": 50.0,
        "koopman_prediction_loss_path_8": 50.0,
    }
    assert "koopman_ema_encoder" not in get_gukno_config().loss_fn
