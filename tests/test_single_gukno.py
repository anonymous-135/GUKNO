"""One GUKNO model: encoder choice, reconstruction rule and former names (2026-12-22)."""

from __future__ import annotations

import json
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from examples.utils.model_factories import get_model_factory
from examples.utils.model_ids import model_path_from_id, parse_model_id, saved_model_ids
from examples.utils.model_io import load_model_export, save_model_export
from examples.utils.problem_specs import get_problem_spec
from examples.utils.training import get_loss_fn_for_model, parse_train_args, prepare_config
from gukno.loss_fns.reconstruction import uses_reconstruction
from gukno.networks.autoencoders.fno_autoencoder import FNOAutoencoder

SMALL = ["--arch.hidden_dim", "8", "--arch.modes", "4", "--arch.num_layers", "1",
         "--arch.koopman_dim", "8"]


def _setup(problem, *options):
    args, config = parse_train_args(["--problem", problem, "--model", "gukno", *SMALL, *options])
    spec = get_problem_spec(problem)
    prepare_config(config, args, spec)
    return spec, config


def _model(spec, config):
    return get_model_factory("gukno")(spec, config.arch, rngs=nnx.Rngs(params=0, dropout=1))


def test_reconstruction_follows_the_encoder():
    for options, expected in (
        ((), False),
        (("--arch.autoencoder_type", "fno"), True),
        (("--loss_fn.include_reconstruction", "true"), True),
        (("--loss_fn.include_reconstruction", "false"), False),
    ):
        _, config = _setup("kdv", *options)
        assert uses_reconstruction(config) is expected
        assert ("autoencoder_loss" in config.loss_fn.weights) is expected


def test_fno_autoencoder_needs_the_reconstruction_loss():
    with pytest.raises(ValueError, match="not invertible"):
        _setup("kdv", "--arch.autoencoder_type", "fno", "--loss_fn.include_reconstruction", "false")


@pytest.mark.parametrize("problem", ("kdv", "nls"))
def test_fno_autoencoder_trains_with_the_default_config(problem):
    spec, config = _setup(problem, "--arch.autoencoder_type", "fno")
    model = _model(spec, config)
    assert isinstance(model.autoencoder, FNOAutoencoder)
    loss_fn = get_loss_fn_for_model("gukno")(config)
    n = spec.train_spatial_discretization[0]
    dtype = jnp.complex64 if spec.train_complex_valued else jnp.float32
    u = jax.random.normal(jax.random.key(0), (2, 9, n, spec.train_channels), dtype)
    weights = dict(config.loss_fn.weights)
    assert set(weights) == set(loss_fn.required_weight_names)

    def objective(m):
        return loss_fn(m, (u[:, 0], u[:, 1:]), weights=weights, ema_model=nnx.clone(m))[0]

    loss, grads = nnx.value_and_grad(objective)(model)
    assert np.isfinite(loss)
    for part in (grads.autoencoder.fno_encoder, grads.autoencoder.fno_decoder):
        norm = sum(float(jnp.sum(jnp.abs(g) ** 2)) for g in jax.tree.leaves(part))
        assert np.isfinite(norm) and norm > 0


def test_models_saved_under_the_former_name_still_load(tmp_path):
    spec, config = _setup("kdv")
    model = _model(spec, config)
    model.eval()
    (tmp_path / "models").mkdir()
    path = save_model_export(model, tmp_path / "models" / "igukno_kdv_old", problem="kdv",
                             model_name="gukno", config=config)
    metadata = json.loads(path.read_text())
    metadata["model"] = "igukno"
    metadata["config"]["arch"]["latent_state"] = "function"  # a former config entry
    path.write_text(json.dumps(metadata))

    assert model_path_from_id(tmp_path, "gukno_kdv_old") == path
    assert parse_model_id("igukno_kdv_old") == ("gukno", "kdv", "old")
    assert saved_model_ids(tmp_path, "gukno_kdv_*") == ["igukno_kdv_old"]
    load_model_export(path, tolerance=0.0)


def test_loader_drops_inactive_removed_options_and_refuses_used_ones(tmp_path):
    spec, config = _setup("kdv")
    model = _model(spec, config)
    model.eval()
    path = save_model_export(model, tmp_path / "old", problem="kdv", model_name="gukno", config=config)
    metadata = json.loads(path.read_text())
    options = metadata["config"]["arch"]["autoencoder_args"]
    options.update(block_type="glow", independent_decoder=False, spline_bins=4, spline_radius=0.2)
    path.write_text(json.dumps(metadata))
    load_model_export(path, tolerance=0.0)

    options["block_type"] = "wavelet"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="earlier commit"):
        load_model_export(path)
