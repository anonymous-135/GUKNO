import inspect

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from baselines.eno import ENO
from baselines.fno_stepper import FNOStepper
from baselines.hnko import HNKO
from examples.utils.model_factories import get_model_factory
from examples.utils.problem_specs import get_problem_spec
from examples.utils.training import parse_train_args, prepare_config


def _linear_stepper(weight=2.0):
    """An FNOStepper whose step is u -> weight * u, so gradients are exact."""

    class LinearStepper(FNOStepper):
        def __init__(self):
            self.weight = nnx.Param(jnp.array(weight))

        def step(self, u):
            return self.weight * u

    return LinearStepper()


@pytest.mark.parametrize(
    "backprop_steps, expected",
    [
        # d/dw of the final state w**4 at w=2, counting only untruncated steps.
        (-1, 4 * 2.0**3),
        (4, 4 * 2.0**3),
        (8, 4 * 2.0**3),
        (2, 2 * 2.0**3),
        (1, 1 * 2.0**3),
    ],
)
def test_fno_stepper_truncates_gradients_at_requested_interval(backprop_steps, expected):
    model = _linear_stepper()
    u0 = jnp.ones((1, 4, 1))

    def loss(m):
        return m(u0, steps=4, backprop_steps=backprop_steps)[:, -1].mean()

    gradient = nnx.grad(loss)(model)

    np.testing.assert_allclose(gradient.weight[...], expected)


def test_fno_stepper_rejects_zero_backprop_steps():
    with pytest.raises(ValueError):
        _linear_stepper()(jnp.ones((1, 4, 1)), steps=4, backprop_steps=0)


def test_eno_evaluation_grid_uses_the_training_coordinate_order():
    model = ENO(
        spatial_discretization=(3, 5),
        spatial_dims=2,
        x_domain=[[0.0, 3.0], [0.0, 10.0]],
        hidden_dim=4,
        num_layers=1,
        rngs=nnx.Rngs(0),
    )

    grid = model.x[...]

    # Axis i of the field is coordinate i, as in examples/zk/dataloaders_eno.py.
    assert grid.shape == (3, 5, 2)
    np.testing.assert_allclose(grid[:, 0, 0], [0.0, 1.0, 2.0])
    np.testing.assert_allclose(grid[0, :, 1], [0.0, 2.0, 4.0, 6.0, 8.0])
    np.testing.assert_allclose(grid, model._make_grid((3, 5)))


def test_fno_stepper_interpolates_linearly_between_steps():
    model = _linear_stepper()
    model.dt = 1.0

    prediction = model.inference(
        jnp.ones((1, 4, 1)), jnp.asarray([0.5, 1.0, 2.5])
    )

    # The steps are 1, 2, 4 and 8.
    np.testing.assert_allclose(prediction[0, :, 0, 0], [1.5, 2.0, 6.0], rtol=1e-6)


@pytest.mark.parametrize(
    "method",
    [
        FNOStepper.inference,
        ENO.inference,
        ENO.__dict__["_resample_spatial"],
        HNKO.inference,
        HNKO._resample_spatial,
    ],
)
def test_baselines_interpolate_linearly_by_default(method):
    parameter = inspect.signature(method).parameters["interpolation_method"]

    assert parameter.default == "linear"


def _eno(dims=1, channels=1, G="dx", seed=0, num_layers=5):
    return ENO(
        spatial_discretization=(4,) * dims,
        temporal_discretization=5,
        hidden_dim=8,
        # Deep enough for the networks to scan over their hidden layers.
        num_layers=num_layers,
        spatial_dims=dims,
        channels=channels,
        x_domain=[[0.0, 6.28]] * dims,
        t_domain=[0.0, 1.0],
        G=G,
        rngs=nnx.Rngs(seed),
    )


def _quadratic_energy(self, u, u_x):
    # F = |grad u|^2 / 2, so that dH/du = -Laplacian(u).
    return 0.5 * jnp.sum(u_x**2)


def _wave(x, dims, channels):
    """u = (sin x0 sin 2 x_last, cos 2 x0), whatever the initial condition."""
    first, last = x[0], x[-1]
    values = [jnp.sin(first), jnp.cos(2 * first)]
    if dims == 2:
        values[0] = values[0] * jnp.sin(2 * last)
    return jnp.stack(values[:channels])


def _terms_of_a_known_field(monkeypatch, G, dims, channels):
    model = _eno(dims=dims, channels=channels, G=G)
    monkeypatch.setattr(ENO, "F", _quadratic_energy)
    monkeypatch.setattr(
        ENO, "_u_point", lambda self, features, t, x: _wave(x, dims, channels)
    )
    x = jnp.asarray(
        np.random.default_rng(0).uniform(0, 6.28, (2, 7, dims)), jnp.float32
    )
    u0 = jnp.zeros((2, *(4,) * dims, channels))
    return model.terms(u0, jnp.zeros((2, 7)), x), x


def _analytic_G_H_du(monkeypatch, G, dims, channels):
    (_, _, rhs), x = _terms_of_a_known_field(monkeypatch, G, dims, channels)
    return rhs, x


def test_eno_time_derivative_follows_the_operator_net(monkeypatch):
    model = _eno(channels=2)
    monkeypatch.setattr(
        ENO,
        "_u_point",
        lambda self, features, t, x: jnp.stack([t**2 * jnp.sin(x[0]), 3 * t]),
    )
    t = jnp.asarray([[0.5, 1.5], [2.0, 0.1]])
    x = jnp.asarray([[[1.0], [2.0]], [[0.3], [4.0]]])

    value, u_t, _ = model.terms(jnp.zeros((2, 4, 2)), t, x)

    np.testing.assert_allclose(
        value, jnp.stack([t**2 * jnp.sin(x[..., 0]), 3 * t], -1), rtol=1e-6
    )
    np.testing.assert_allclose(
        u_t, jnp.stack([2 * t * jnp.sin(x[..., 0]), 3 * jnp.ones_like(t)], -1), rtol=1e-6
    )


@pytest.mark.parametrize("G", ["-1", "dx", "dx2"])
def test_eno_operators_on_a_scalar_1d_field(monkeypatch, G):
    out, x = _analytic_G_H_du(monkeypatch, G, dims=1, channels=1)

    # dH/du = -u_xx = sin x.
    x = x[..., 0:1]
    expected = {"-1": -jnp.sin(x), "dx": jnp.cos(x), "dx2": -jnp.sin(x)}[G]
    np.testing.assert_allclose(out, expected, atol=1e-5)


@pytest.mark.parametrize("G", ["-1", "dx", "dx2"])
def test_eno_operators_sum_over_two_dimensions(monkeypatch, G):
    out, x = _analytic_G_H_du(monkeypatch, G, dims=2, channels=1)

    # u = sin(a) sin(2b), so dH/du = -Laplacian(u) = 5u.
    a, b = x[..., 0:1], x[..., 1:2]
    H_du = 5 * jnp.sin(a) * jnp.sin(2 * b)
    gradient_sum = 5 * (
        jnp.cos(a) * jnp.sin(2 * b) + 2 * jnp.sin(a) * jnp.cos(2 * b)
    )
    expected = {"-1": -H_du, "dx": gradient_sum, "dx2": -5 * H_du}[G]
    np.testing.assert_allclose(out, expected, atol=1e-4)


def test_eno_J_couples_the_two_components(monkeypatch):
    out, x = _analytic_G_H_du(monkeypatch, "J", dims=1, channels=2)

    # dH/du = (sin x, 4 cos 2x), and J(a, b) = (-b, a).
    x = x[..., 0]
    expected = jnp.stack([-4 * jnp.cos(2 * x), jnp.sin(x)], axis=-1)
    np.testing.assert_allclose(out, expected, atol=1e-5)


@pytest.mark.parametrize("G, axis", [("dx0", 0), ("dx1", 1)])
def test_eno_operators_along_one_axis(monkeypatch, G, axis):
    out, x = _analytic_G_H_du(monkeypatch, G, dims=2, channels=1)

    # dH/du = 5 sin(a) sin(2b).
    a, b = x[..., 0:1], x[..., 1:2]
    expected = (
        5 * jnp.cos(a) * jnp.sin(2 * b),
        10 * jnp.sin(a) * jnp.cos(2 * b),
    )[axis]
    np.testing.assert_allclose(out, expected, atol=1e-4)


@pytest.mark.parametrize("problem, G", [("kdv", "dx"), ("nls", "J"), ("zk", "dx1")])
def test_eno_receives_the_operator_of_the_problem(problem, G):
    args, config = parse_train_args(["--problem", problem, "--model", "eno"])
    spec = get_problem_spec(problem)
    prepare_config(config, args, spec)

    model = get_model_factory("eno")(spec, config.arch, rngs=nnx.Rngs(0))

    assert config.arch.G == model.G == G


def test_eno_is_not_configured_for_compressible_euler():
    args, config = parse_train_args(["--problem", "ce", "--model", "eno"])
    spec = get_problem_spec("ce")
    prepare_config(config, args, spec)

    with pytest.raises(ValueError, match="not configured"):
        get_model_factory("eno")(spec, config.arch, rngs=nnx.Rngs(0))


def test_eno_operator_can_be_overridden():
    args, config = parse_train_args(
        ["--problem", "nls", "--model", "eno", "--arch.G", "dx"]
    )
    prepare_config(config, args, get_problem_spec("nls"))

    assert config.arch.G == "dx"


@pytest.mark.parametrize(
    "dims, channels, G", [(1, 1, "J"), (1, 3, "J"), (1, 1, "dxx"), (1, 1, "dx1")]
)
def test_eno_rejects_invalid_operators(dims, channels, G):
    with pytest.raises(ValueError):
        _eno(dims=dims, channels=channels, G=G)


@pytest.mark.parametrize("G", ["-1", "dx", "dx2", "J", "dx1"])
def test_eno_physics_loss_trains_both_networks(G):
    model = _eno(dims=2, channels=2, G=G)
    rng = np.random.default_rng(0)
    u0 = jnp.asarray(rng.standard_normal((2, 4, 4, 2)), jnp.float32)
    t = jnp.asarray(rng.uniform(0, 1, (2, 5)), jnp.float32)
    x = jnp.asarray(rng.uniform(0, 6.28, (2, 5, 2)), jnp.float32)

    @nnx.jit
    def gradients(model):
        return nnx.grad(lambda m: sum(jnp.sum(a**2) for a in m.terms(u0, t, x)))(model)

    assert all(a.shape == (2, 5, 2) for a in model.terms(u0, t, x))
    grads = gradients(model)
    for network in ("operator_net", "energy_net"):
        leaves = jax.tree.leaves(nnx.to_pure_dict(grads[network]))
        assert all(np.all(np.isfinite(leaf)) for leaf in leaves)
        assert any(np.any(leaf != 0) for leaf in leaves)


@pytest.mark.parametrize("dims, num_points", [(1, 37), (2, 7)])
def test_eno_grid_evaluation_matches_pointwise_evaluation(dims, num_points):
    model = _eno(dims=dims, channels=2, G="dx" if dims == 1 else "dx1")
    rng = np.random.default_rng(0)
    u0 = jnp.asarray(rng.standard_normal((3, *(4,) * dims, 2)), jnp.float32)
    t = jnp.asarray(rng.uniform(0, 1, num_points), jnp.float32)
    grid = (5,) * dims
    x = jnp.asarray(rng.uniform(0, 6.28, (*grid, dims)), jnp.float32)

    on_grid = model(u0, t=t, x=x)

    assert on_grid.shape == (3, num_points, *grid, 2)
    # Compare every point with an evaluation of that point alone.
    for time_index in (0, num_points - 1):
        for space_index in np.ndindex(*grid):
            value, _, _ = model.terms(
                u0,
                jnp.broadcast_to(t[time_index], (3, 1)),
                jnp.broadcast_to(x[space_index], (3, 1, dims)),
            )
            np.testing.assert_allclose(
                on_grid[(slice(None), time_index, *space_index)],
                value[:, 0],
                rtol=1e-5,
                atol=1e-6,
            )


def test_eno_inference_continues_past_the_training_interval():
    model = _eno(dims=1, channels=1)
    model.t_max = 1.0
    u0 = jnp.asarray(np.random.default_rng(0).standard_normal((2, 4, 1)), jnp.float32)
    one = jnp.asarray([1.0])

    prediction = model.inference(u0, jnp.asarray([0.5, 1.0, 2.5]))

    after_two_intervals = model(model(u0, t=one)[:, 0], t=one)[:, 0]
    expected = jnp.stack(
        [
            model(u0, t=jnp.asarray([0.5]))[:, 0],
            model(u0, t=one)[:, 0],
            model(after_two_intervals, t=jnp.asarray([0.5]))[:, 0],
        ],
        axis=1,
    )
    assert prediction.shape == (2, 3, 4, 1)
    np.testing.assert_allclose(prediction, expected, rtol=1e-5, atol=1e-6)
