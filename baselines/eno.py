"""
A reimplementation of the ENO in "Energy-consistent Neural Operators
for Hamiltonian and Dissipative Partial Differential Equations" by
Yusuke Tanaka, Takaharu Yaguchi, Tomoharu Iwata, Naonori Ueda.
Hyperparameters are chosen to match the original paper.

The implementation can handle PDEs of any number of dimensions and channels by flattening.
The base operator net is an MLP which takes the intial condition u_0
together with a query point (x,t) as input, as suggested in the original paper.

Everything is written for a single query point and mapped over points and
samples with ``jax.vmap``. The derivatives that define the physics term, namely
u_t, u_x and G(dH/du), then follow from ordinary forward-mode and reverse-mode
differentiation of that one point's function.
"""

import math

from flax import nnx
import jax
import jax.numpy as jnp

from gukno.networks.backbones.mlp import MLP
from gukno.utils.complex_real_conversion import complex_to_real, real_to_complex
from gukno.utils.resample import resample_spatial

# Candidates for the operator in du/dt = G(dH/du). The first three are those of
# the ENO paper, with the derivatives summed over the spatial dimensions:
#   "-1"    G = -1
#   "dx"    G = sum_d d/dx_d
#   "dx2"   G = sum_d d^2/dx_d^2
# The paper selects among these on validation data. It does not cover coupled
# components or a derivative along a single axis, so two kinds are added:
#   "J"     (a, b) -> (-b, a), the canonical skew-symmetric operator for a pair
#           of components such as the real and imaginary parts of a field.
#   "dx0", "dx1"
#           G = d/dx_d along one spatial axis, counted as in the data arrays.
# The sign of G is immaterial for the skew-symmetric operators, since the energy
# network can absorb it. Each problem names its operator in its ProblemSpec.
ENO_OPERATORS = ("-1", "dx", "dx2", "J", "dx0", "dx1")

# Query points evaluated together when predicting on a grid.
POINTS_PER_CHUNK = 200


class ENO(nnx.Module):
    def __init__(
        self,
        spatial_discretization=(64,),
        temporal_discretization=65,
        hidden_dim=200,
        num_layers=3,
        spatial_dims=1,
        channels=1,
        activation=nnx.tanh,
        kernel_init=nnx.initializers.xavier_normal(),
        x_domain=[[0, 20.0]],
        t_domain=[0, 2.0],
        dt=1.0,
        periodic=True,
        G="dx",  # one of ENO_OPERATORS
        t_max=2.0,
        *,
        rngs,
    ):
        if G not in ENO_OPERATORS:
            raise ValueError(f"Unknown G {G!r}. Expected one of {ENO_OPERATORS}.")
        if G == "J" and channels != 2:
            raise ValueError(
                "G='J' couples a pair of components, so it requires channels=2 "
                f"(got {channels})."
            )
        if G in {"dx0", "dx1"} and int(G[-1]) >= spatial_dims:
            raise ValueError(
                f"G={G!r} needs more than {spatial_dims} spatial dimension(s)."
            )

        self.channels = channels
        self.spatial_dims = spatial_dims
        self.spatial_discretization = spatial_discretization
        self.temporal_discretization = temporal_discretization
        self.dt = dt
        self.periodic = periodic
        self.x_domain = x_domain
        self.G = G
        self.t_max = t_max

        axes = [
            jnp.linspace(*x_domain[d], spatial_discretization[d], endpoint=False)
            for d in range(spatial_dims)
        ]
        self.x = nnx.Variable(jnp.stack(jnp.meshgrid(*axes, indexing="ij"), axis=-1))
        self.t = nnx.Variable(
            jnp.linspace(t_domain[0], t_domain[1], temporal_discretization)
        )

        self.operator_net = MLP(
            math.prod(spatial_discretization) * channels + 1 + spatial_dims,  # u0_flat + t + x
            channels,
            hidden_dim,
            num_layers,
            activation=activation,
            kernel_init=kernel_init,
            rngs=rngs,
        )
        self.energy_net = MLP(
            channels * (1 + spatial_dims),
            1,
            hidden_dim,
            num_layers,
            activation=activation,
            kernel_init=kernel_init,
            rngs=rngs,
        )

    # ------------------------------------------------------------------
    # Building blocks. ``_u_point`` and ``F`` act on a single query point.

    def _initial_features(self, u0):
        """The initial condition's share of the operator net's first layer.

        It is the same at every query point, so it is computed once per sample.
        u0: (batch_size, spatial..., channels) -> (batch_size, hidden_dim)
        """
        kernel, bias = self.operator_net.first_layer_parameters()
        n_inputs = kernel.shape[0] - 1 - self.spatial_dims
        return u0.reshape(u0.shape[0], -1) @ kernel[:n_inputs] + bias

    def _u_point(self, features, t, x):
        """The solution at one point: features (hidden_dim,), t (), x (D,) -> (C,)."""
        kernel, _ = self.operator_net.first_layer_parameters()
        n_inputs = kernel.shape[0] - 1 - self.spatial_dims
        coordinates = jnp.concatenate([t[None], x])
        return self.operator_net.forward_from_preactivation(
            features + coordinates @ kernel[n_inputs:]
        )

    def F(self, u, u_x):
        """
        The energy density F(u, u_x), the integrand of the Hamiltonian functional.
        u: (channels,)
        u_x: (spatial_dims, channels)
        Returns: a scalar
        """
        return self.energy_net.apply_arrays(
            jnp.concatenate([u, u_x.reshape(-1)])
        )[0]

    def _terms_at_point(self, features, t, x):
        """u, u_t and G(dH/du) at one point, each of shape (channels,)."""

        def u(t, x):
            return self._u_point(features, t, x)

        def u_and_u_x(x):
            # u_x has shape (spatial_dims, channels).
            u_x, value = jax.jacfwd(lambda x: (u(t, x),) * 2, has_aux=True)(x)
            return value, u_x.T

        def H_du(x):
            """dH/du = dF/du - sum_d d/dx_d (dF/du_{x_d})"""

            def energy_gradients(x):
                dF_du, dF_du_x = jax.grad(self.F, argnums=(0, 1))(*u_and_u_x(x))
                return dF_du_x, dF_du

            flux_jacobian, dF_du = jax.jacfwd(energy_gradients, has_aux=True)(x)
            return dF_du - jnp.einsum("dcd->c", flux_jacobian)

        if self.G == "-1":
            rhs = -H_du(x)
        elif self.G == "dx":
            rhs = jax.jacfwd(H_du)(x).sum(axis=-1)
        elif self.G in {"dx0", "dx1"}:
            rhs = jax.jacfwd(H_du)(x)[:, int(self.G[-1])]
        elif self.G == "dx2":
            rhs = jnp.einsum("cdd->c", jax.jacfwd(jax.jacfwd(H_du))(x))
        else:  # "J"
            first, second = H_du(x)
            rhs = jnp.stack([-second, first])

        value, u_t = jax.jvp(lambda t: u(t, x), (t,), (jnp.ones_like(t),))
        return value, u_t, rhs

    # ------------------------------------------------------------------

    def terms(self, u0, t, x):
        """
        The solution, its time derivative and G(dH/du) at query points, for the
        training loss.
        u0: (batch_size, spatial..., channels)
        t: (batch_size, num_points)
        x: (batch_size, num_points, spatial_dims)
        Returns three arrays of shape (batch_size, num_points, channels).
        """
        over_points = jax.vmap(self._terms_at_point, in_axes=(None, 0, 0))
        return jax.vmap(over_points)(self._initial_features(u0), t, x)

    def __call__(self, u0, t=None, x=None):
        """
        Evaluate the solution on the grid t x x, shared by all samples.
        u0: (batch_size, spatial..., channels)
        t: (num_t,) or None to use self.t
        x: (spatial..., spatial_dims) or None to use self.x
        Returns: (batch_size, num_t, spatial..., channels)
        """
        t = self.t[...] if t is None else t
        x = self.x[...] if x is None else x
        grid_shape = (t.shape[0], *x.shape[:-1])
        t_points = jnp.broadcast_to(
            t.reshape(-1, *([1] * self.spatial_dims)), grid_shape
        ).reshape(-1)
        x_points = jnp.broadcast_to(x, (*grid_shape, self.spatial_dims)).reshape(
            -1, self.spatial_dims
        )
        features = self._initial_features(u0)

        def at_point(point):
            t_point, x_point = point
            return jax.vmap(self._u_point, in_axes=(0, None, None))(
                features, t_point, x_point
            )

        values = jax.lax.map(
            at_point, (t_points, x_points), batch_size=POINTS_PER_CHUNK
        )  # (points, batch_size, channels)
        return values.transpose(1, 0, 2).reshape(u0.shape[0], *grid_shape, self.channels)

    def inference(self, u0, t, x=None, interpolation_method="linear"):
        """
        Evaluate ENO at the requested times, which must be in ascending order.

        ENO is a continuous query model, so no interpolation is needed in time.
        To handle times outside of the training range, we apply the model autoregressively, using the last prediction as the new initial condition.
        This way, the time input never exceeds the training range.
        """
        if self.t_max <= 0:
            raise ValueError(f"t_max must be positive, got {self.t_max}.")

        t = jnp.asarray(t)
        if not jnp.issubdtype(t.dtype, jnp.inexact):
            t = t.astype(jnp.float32)
        u0 = jnp.asarray(u0)
        convert_back = jnp.issubdtype(u0.dtype, jnp.complexfloating)
        if convert_back:
            if self.channels != u0.shape[-1] * 2:
                raise ValueError(
                    "Complex input requires convert_complex_to_real with channels=2*C. "
                    f"Got channels={self.channels}, complex_channels={u0.shape[-1]}."
                )
            u0 = complex_to_real(u0)

        output_spatial_discretization = tuple(u0.shape[1:-1])
        u0 = self._resample_spatial(
            u0,
            self.spatial_discretization,
            interpolation_method=interpolation_method,
        )
        if x is None and output_spatial_discretization != tuple(self.spatial_discretization):
            x = self._make_grid(output_spatial_discretization)

        t_max = jnp.asarray(self.t_max, dtype=t.dtype)

        def advance_interval(carry):
            u0_current, interval_start = carry
            return self(u0_current, t=t_max[None])[:, 0], interval_start + t_max

        def predict(carry, t_query):
            carry = jax.lax.while_loop(
                lambda c: c[1] + t_max < t_query, advance_interval, carry
            )
            u0_current, interval_start = carry
            return carry, self(u0_current, t=(t_query - interval_start)[None], x=x)[:, 0]

        _, predictions = jax.lax.scan(
            predict, (u0, jnp.zeros((), dtype=t.dtype)), t
        )
        predictions = jnp.moveaxis(predictions, 0, 1)
        return real_to_complex(predictions) if convert_back else predictions

    def _resample_spatial(self, u0, spatial_discretization, interpolation_method="linear"):
        return resample_spatial(
            u0,
            tuple(spatial_discretization),
            periodic=self.periodic,
            method=interpolation_method,
        )

    def _make_grid(self, spatial_discretization):
        axes = [
            jnp.linspace(*self.x_domain[d], spatial_discretization[d], endpoint=False)
            for d in range(self.spatial_dims)
        ]
        return jnp.stack(jnp.meshgrid(*axes, indexing="ij"), axis=-1)
