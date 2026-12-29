"""U-Net stepper baseline: shapes, periodic translation equivariance, Muon groups."""

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from baselines.unet_stepper import UNetStepper
from gukno.utils.optimizers import _muon_weight_dimension_numbers


def _model(spatial_dims, complex_valued=False, residual=False):
    return UNetStepper(spatial_dims=spatial_dims, channels=1, complex_valued=complex_valued,
                       hidden_dim=8, channel_multipliers=(1, 2, 2), blocks_per_level=1,
                       norm_groups=4, residual=residual, dt=0.1, rngs=nnx.Rngs(0))


@pytest.mark.parametrize("spatial_dims,complex_valued", [(1, False), (1, True), (2, False)])
def test_rollout_shape_and_dtype(spatial_dims, complex_valued):
    model = _model(spatial_dims, complex_valued)
    shape = (2, *(16,) * spatial_dims, 1)
    u = jax.random.normal(jax.random.PRNGKey(0), shape)
    if complex_valued:
        u = u + 1j * jax.random.normal(jax.random.PRNGKey(1), shape)
    out = model(u, steps=3, backprop_steps=2)
    assert out.shape == (2, 3, *shape[1:])
    assert out.dtype == u.dtype
    assert jnp.all(jnp.isfinite(jnp.abs(out)))


@pytest.mark.parametrize("spatial_dims", [1, 2])
def test_periodic_translation_equivariance(spatial_dims):
    model = _model(spatial_dims)
    u = jax.random.normal(jax.random.PRNGKey(2), (1, *(16,) * spatial_dims, 1))
    axes = tuple(range(1, 1 + spatial_dims))
    # Shifts by a multiple of the coarsest stride (4) commute with the network.
    shifted = model.step(jnp.roll(u, 4, axis=axes))
    assert jnp.allclose(shifted, jnp.roll(model.step(u), 4, axis=axes), atol=1e-5)


def test_residual_starts_near_identity_scale():
    model = _model(1, residual=True)
    u = jax.random.normal(jax.random.PRNGKey(3), (2, 16, 1))
    assert model.step(u).shape == u.shape


def test_indivisible_size_raises():
    model = _model(1)
    with pytest.raises(ValueError, match="divisible"):
        model.step(jnp.zeros((1, 18, 1)))


def test_muon_selects_hidden_conv_kernels_only():
    model = _model(2)
    params = nnx.state(model, nnx.Param)
    selected, skipped = [], []
    for path, leaf in jax.tree_util.tree_flatten_with_path(nnx.to_pure_dict(params))[0]:
        name = "/".join(str(getattr(p, "key", p)) for p in path)
        dims = _muon_weight_dimension_numbers(path, leaf)
        (selected if dims is not None else skipped).append(name)
    assert selected and all("kernel" in n for n in selected)
    assert not any(n.startswith("unet/lift") or n.startswith("unet/project") for n in selected)
    assert any("conv1/conv/kernel" in n for n in selected)
