from flax import nnx
import jax.numpy as jnp
import jax
import interpax
from gukno.networks.mlp import MLP
from gukno.utils.complex_real_conversion import complex_to_real, real_to_complex
import math

"""
A reimplementation of the ENO in "Energy-consistent Neural Operators
for Hamiltonian and Dissipative Partial Differential Equations" by
Yusuke Tanaka, Takaharu Yaguchi, Tomoharu Iwata, Naonori Ueda.
Hyperparameters are chosen to match the original paper.

The implementation can handle PDEs of any number of dimensions and channels by flattening.
The base operator net is an MLP which takes the intial condition u_0
together with a query point (x,t) as input, as suggested in the original paper.
"""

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
        G="dx",  # "-1", "dx" or "dx2"
        t_max = 2.0,
        *,
        rngs,
    ):
        self.channels = channels
        self.spatial_dims = spatial_dims
        self.spatial_discretization = spatial_discretization
        self.temporal_discretization = temporal_discretization
        self.dt = dt
        self.periodic = periodic
        self.x_domain = x_domain

        self.x  = nnx.Variable(jnp.stack(
            jnp.meshgrid(*[jnp.linspace(
                x_domain[i][0],
                x_domain[i][1],
                spatial_discretization[i],
                endpoint=False) for i in range(spatial_dims)]),
            axis=-1
            )
        )
        self.t = nnx.Variable(
            jnp.linspace(t_domain[0], t_domain[1], self.temporal_discretization)
        )

        self.operator_net = MLP(
            math.prod(self.spatial_discretization) * self.channels + 1 + spatial_dims,  # u0_flat + t + x
            self.channels,
            hidden_dim,
            num_layers,
            activation=activation,
            kernel_init=kernel_init,
            rngs=rngs,
        )

        self.energy_net = MLP(
            self.channels * (1 + spatial_dims),
            1,
            hidden_dim,
            num_layers,
            activation=activation,
            kernel_init=kernel_init,
            rngs=rngs,
        )

        if G == "-1":
            self.G = lambda H_du: lambda x, model: -H_du(x, model)
        elif G == "dx":
            self.G = lambda H_du: nnx.grad(H_du)
        elif G == "dx2":
            self.G = lambda H_du: nnx.grad(lambda x, model: nnx.grad(H_du)(x, model))
        else:
            raise ValueError(f"Unknown G {G}")

        self.t_max = t_max

    def _resample_spatial(self, u0, spatial_discretization, interpolation_method="akima"):
        spatial_shape = tuple(u0.shape[1:-1])
        target_shape = tuple(spatial_discretization)
        if spatial_shape == target_shape:
            return u0

        if len(target_shape) != self.spatial_dims:
            raise ValueError(
                f"Expected {self.spatial_dims} spatial dimensions, got target shape {target_shape}."
            )

        values = jnp.moveaxis(u0, tuple(range(1, 1 + self.spatial_dims)), tuple(range(self.spatial_dims)))

        if self.spatial_dims == 1:
            x = jnp.linspace(0.0, 1.0, spatial_shape[0])
            xq = jnp.linspace(0.0, 1.0, target_shape[0])
            values = interpax.interp1d(
                xq,
                x,
                values,
                method=interpolation_method,
                extrap=True,
            )
        elif self.spatial_dims == 2:
            x = jnp.linspace(0.0, 1.0, spatial_shape[0])
            y = jnp.linspace(0.0, 1.0, spatial_shape[1])
            xq, yq = jnp.meshgrid(
                jnp.linspace(0.0, 1.0, target_shape[0]),
                jnp.linspace(0.0, 1.0, target_shape[1]),
                indexing="ij",
            )
            values = interpax.interp2d(
                xq.ravel(),
                yq.ravel(),
                x,
                y,
                values,
                method=interpolation_method,
                extrap=True,
            ).reshape(*target_shape, *values.shape[2:])
        elif self.spatial_dims == 3:
            x = jnp.linspace(0.0, 1.0, spatial_shape[0])
            y = jnp.linspace(0.0, 1.0, spatial_shape[1])
            z = jnp.linspace(0.0, 1.0, spatial_shape[2])
            xq, yq, zq = jnp.meshgrid(
                jnp.linspace(0.0, 1.0, target_shape[0]),
                jnp.linspace(0.0, 1.0, target_shape[1]),
                jnp.linspace(0.0, 1.0, target_shape[2]),
                indexing="ij",
            )
            values = interpax.interp3d(
                xq.ravel(),
                yq.ravel(),
                zq.ravel(),
                x,
                y,
                z,
                values,
                method=interpolation_method,
                extrap=True,
            ).reshape(*target_shape, *values.shape[3:])
        else:
            raise ValueError(f"Unsupported spatial_dims={self.spatial_dims}.")

        return jnp.moveaxis(values, tuple(range(self.spatial_dims)), tuple(range(1, 1 + self.spatial_dims)))

    def _make_grid(self, spatial_discretization):
        axes = [
            jnp.linspace(
                self.x_domain[i][0],
                self.x_domain[i][1],
                spatial_discretization[i],
                endpoint=False,
            )
            for i in range(self.spatial_dims)
        ]
        return jnp.stack(jnp.meshgrid(*axes, indexing="ij"), axis=-1)

    def apply_to_grid(self, fn, u0, t=None, x=None):
        """
        u0 : (batch_size, nx)
        t: (num_t,) or None to use self.t
        x: (num_x, spatial_dims) or None to use self.x
        Returns: (batch_size, num_t, num_x)
        """
        if t is None:
            t = self.t[...]
        if x is None:
            x = self.x[...]

        batch_size = u0.shape[0]
        temporal_resolution = t.shape[0]
        spatial_resolution = x.shape[:-1]
        out_shape = (batch_size, temporal_resolution, *spatial_resolution, self.channels)

        t = jnp.expand_dims(t, tuple(range(-1, -1-self.spatial_dims, -1)))[None, ...]
        t = jnp.broadcast_to(t, out_shape[:-1]).reshape(batch_size, -1)
        x = jnp.broadcast_to(x[None, None, ...], out_shape[:-1] + (self.spatial_dims,)).reshape(batch_size, -1, self.spatial_dims)

        # t now has shape (batch_size, num_points)
        # x has shape (batch_size, num_points, spatial_dims)
        # Evaluate query points in chunks to avoid materializing the entire forward pass at once.
        num_points = t.shape[1]
        max_points_per_chunk = 200
        pad_points = (-num_points) % max_points_per_chunk

        if pad_points > 0:
            t = jnp.pad(t, ((0, 0), (0, pad_points)), mode="edge")
            x = jnp.pad(x, ((0, 0), (0, pad_points), (0, 0)), mode="edge")

        num_chunks = t.shape[1] // max_points_per_chunk
        t_chunks = t.reshape(batch_size, num_chunks, max_points_per_chunk).swapaxes(0, 1)
        x_chunks = x.reshape(batch_size, num_chunks, max_points_per_chunk, self.spatial_dims).swapaxes(0, 1)

        @nnx.scan(in_axes=(nnx.Carry, 0, 0), out_axes=(nnx.Carry, 0), length=num_chunks, graph=False)
        def scan_chunks(model, t_chunk, x_chunk):
            return model, fn(model, u0, t_chunk, x_chunk) # XXX uses model.u not fn! temporary

        _, y_chunks = scan_chunks(self, t_chunks, x_chunks)
        y = y_chunks.swapaxes(0, 1).reshape(batch_size, -1, self.channels)

        return y[:, :num_points].reshape(out_shape)

    def __call__(self, u0, t=None, x=None):
        #TODO: need to handle when t is outside of the training range. use last prediction as new initial condition and roll out autoregressively?
        # what should t_max be? t_max = end of training range
        """
        u0 : (batch_size, nx, channels)
        t: (num_t,) or None to use self.t
        x: (num_x,) or None to use self.x
        Returns: (batch_size, num_t, num_x, channels)
        """
        return self.apply_to_grid(ENO.u, u0, t, x)

    def inference(self, u0, t, x=None, interpolation_method="akima"):
        """
        Evaluate ENO at requested times.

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
        convert_back = False
        if jnp.issubdtype(u0.dtype, jnp.complexfloating):
            complex_channels = u0.shape[-1]
            if self.channels != complex_channels * 2:
                raise ValueError(
                    "Complex input requires convert_complex_to_real with channels=2*C. "
                    f"Got channels={self.channels}, complex_channels={complex_channels}."
                )
            u0 = complex_to_real(u0)
            convert_back = True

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
            model, (u0_current, interval_start) = carry
            u_next = ENO.__call__(model, u0_current, t=jnp.expand_dims(t_max, 0), x=None)[:, -1]
            return model, (u_next, interval_start + t_max)

        def scan_time(carry, t_query):
            carry = nnx.while_loop(
                lambda c: c[1][1] + t_max < t_query,
                advance_interval,
                carry,
            )
            model, (u0_current, interval_start) = carry
            u_pred = ENO.__call__(model, u0_current, t=jnp.expand_dims(t_query - interval_start, 0), x=x)[:, 0]
            return carry, u_pred

        _, u_preds = nnx.scan(scan_time, in_axes=(nnx.Carry, 0), out_axes=(nnx.Carry, 0))(
            (self, (u0, jnp.asarray(0.0, dtype=t.dtype))), t
        )

        u_preds = jnp.moveaxis(u_preds, 0, 1)
        if convert_back:
            u_preds = real_to_complex(u_preds)
        return u_preds

    def u(self, u0, t, x):
        """
        Evaluates the operator net at query points (t, x) for a given initial conditions u0.
        u0: (batch_size, nx, channels)
        t: (batch_size, num_points)
        x: (batch_size, num_points, spatial_dims)
        Returns: (batch_size, num_points, channels)
        """

        u0 = u0.reshape(*u0.shape[:-2], -1)  # flatten spatial dimensions and channels
        u0 = jnp.broadcast_to( # broadcast u0 to match the shape of t and x, adding num_points dimension
            u0.reshape(u0.shape[0], 1, -1),
            (u0.shape[0], t.shape[-1], math.prod(self.spatial_discretization) * self.channels),
        )
        t = t[..., None]

        return self.operator_net(jnp.concatenate([u0, t, x], axis=-1))

    def u_t(self, u0, t, x):
        batch_size, num_points = t.shape
        _, vjp_fn = nnx.vjp(  # ty:ignore[invalid-assignment]
            lambda t, model: ENO.u(model, u0, t, x), t, self, graph=False
        )
        return nnx.vmap(lambda z: vjp_fn(z)[0], out_axes=-1)(
            jnp.broadcast_to(
                jnp.expand_dims(jnp.eye(self.channels), (1, 2)),
                (self.channels, batch_size, num_points, self.channels),
            )
        )

    def u_x(self, u0, t, x):
        """
        Compute the gradient of the operator net at query points (t, x) for a given initial conditions u0,
        with respect to x.
        u0: (batch_size, nx, channels)
        t: (batch_size, num_points)
        x: (batch_size, num_points, spatial_dims)
        Returns: (batch_size, num_points, spatial_dims, channels)
        """
        batch_size, num_points = t.shape
        primals, vjp_fn = nnx.vjp(  # ty:ignore[invalid-assignment]
            lambda x, model: ENO.u(model, u0, t, x), x, self, graph=False
        )
        return nnx.vmap(lambda z: vjp_fn(z)[0], out_axes=-1)(
            jnp.broadcast_to(
                jnp.expand_dims(jnp.eye(self.channels), (1, 2)),
                (self.channels, batch_size, num_points, self.channels),
            )
        )

    def F(self, u, u_x):
        """
        Evaluates F(u, u_x) where F is the energy density (the integrand of the Hamiltonian functional).
        u: (batch_size, num_points, channels)
        u_x: (batch_size, num_points, spatial_dims, channels)
        Returns: (batch_size, num_points)
        """
        u_x = u_x.reshape(*u_x.shape[:-2], -1)  # flatten spatial_dims and channels
        return self.energy_net(jnp.concatenate([u, u_x], -1))[..., 0]

    def G_H_du(self, u0, t, x):
        """
        Evaluates G(H_du) (the RHS of the Hamiltonian PDE) at a query points (t, x) for a given initial condition u0.
        u0: (batch_size, spatial_discretization)
        t: (batch_size, query_points,)
        x: (batch_size, query_points,)
        Returns: (batch_size, query_points)
        """
        batch_size, num_points = t.shape

        def u(x, model):
            return ENO.u(model, u0, t, x)

        def u_x(x, model):
            return ENO.u_x(model, u0, t, x)

        F_du = nnx.grad(lambda u, u_x, model: ENO.F(model, u, u_x).sum())
        F_du_x = nnx.grad(lambda u_x, u, model: ENO.F(model, u, u_x).sum())

        F_du_x_dx_vjp_fn = lambda x: nnx.vjp(  # noqa: E731
            lambda x, model: F_du_x(u_x(x, model), u(x, model), model),
            x,
            self,
            graph=False,
        )
        F_du_x_dx = lambda x: nnx.vmap(lambda z: F_du_x_dx_vjp_fn(x)[1](z)[0], out_axes=-1)(  # noqa: E731
            jnp.broadcast_to(
                jnp.expand_dims(jnp.eye(self.channels), (1, 2, 3)),
                (self.channels, batch_size, num_points, self.spatial_dims, self.channels),
            )
        )

        def H_du(x, model):
            return F_du(u(x, model), u_x(x, model), model) - F_du_x_dx(x).sum(axis=-2)

        _, G_vjp_fn = nnx.vjp(H_du, x, self, graph=False)  # ty:ignore[invalid-assignment]

        return nnx.vmap(lambda z: G_vjp_fn(z)[0], out_axes=-1)(
            jnp.broadcast_to(
                jnp.expand_dims(jnp.eye(self.channels), (1, 2)),
                (self.channels, batch_size, num_points, self.channels),
            )
        ).sum(-2)

"""
For reference, we also implement a simpler version of the ENO which only handles scalar 1D PDEs.
For these systems, the two versions give the exact same results.
This serves as a sanity check, as the gradients are more straightforward to compute in this case.
"""

class ENO_1D(nnx.Module):
    def __init__(
        self,
        spatial_discretization=64,
        temporal_discretization=65,
        hidden_dim=200,
        num_layers=3,
        activation=nnx.tanh,
        kernel_init=nnx.initializers.xavier_normal(),
        x_domain=[0, 20.0],
        t_domain=[0, 2.0],
        dt=1.0,
        periodic=True,
        G="dx",  # "-1", "dx" or "dx2"
        *,
        rngs,
    ):
        if isinstance(spatial_discretization, tuple):
            spatial_discretization = spatial_discretization[0]
        self.spatial_discretization = spatial_discretization
        self.temporal_discretization = temporal_discretization
        self.dt = dt
        self.periodic = periodic
        self.x_domain = x_domain

        self.x = nnx.Variable(
            jnp.linspace(x_domain[0], x_domain[1], self.spatial_discretization)
        )
        self.t = nnx.Variable(
            jnp.linspace(t_domain[0], t_domain[1], self.temporal_discretization)
        )

        self.operator_net = MLP(
            self.spatial_discretization + 2,  # u0_flat + t + x
            1,
            hidden_dim,
            num_layers,
            activation=activation,
            kernel_init=kernel_init,
            rngs=rngs,
        )
        self.energy_net = MLP(
            2,
            1,
            hidden_dim,
            num_layers,
            activation=activation,
            kernel_init=kernel_init,
            rngs=rngs,
        )

        if G == "-1":
            self.G = lambda H_du: lambda x, model: -H_du(x, model)
        elif G == "dx":
            self.G = lambda H_du: nnx.grad(H_du)
        elif G == "dx2":
            self.G = lambda H_du: nnx.grad(lambda x, model: nnx.grad(H_du)(x, model))
        else:
            raise ValueError(f"Unknown G {G}")

    def _resample_spatial(self, u0, spatial_discretization, interpolation_method="akima"):
        spatial_shape = tuple(u0.shape[1:-1])
        target_shape = (spatial_discretization,)
        if spatial_shape == target_shape:
            return u0

        values = jnp.moveaxis(u0, 1, 0)

        x = jnp.linspace(0.0, 1.0, spatial_shape[0])
        xq = jnp.linspace(0.0, 1.0, target_shape[0])
        values = interpax.interp1d(
            xq,
            x,
            values,
            method=interpolation_method,
            extrap=True,
        )

        return jnp.moveaxis(values, 0, 1)

    def _make_grid(self, spatial_discretization):
        return jnp.linspace(
            self.x_domain[0],
            self.x_domain[1],
            spatial_discretization,
            endpoint=False,
        )

    def __call__(self, u0, t=None, x=None):
        """
        u0 : (batch_size, nx)
        t: (num_t,) or None to use self.t
        x: (num_x) or None to use self.x
        Returns: (batch_size, num_t, num_x, 1)
        """
        if t is None:
            t = self.t[...]
        if x is None:
            x = self.x[...]

        out_shape = (len(t), len(x))
        batch_size = u0.shape[0]

        x, t = jax.tree.map(
            lambda z: jnp.broadcast_to(
                jnp.ravel(z)[None, :], (batch_size, math.prod(out_shape))
            ),
            jnp.meshgrid(x, t),
        )

        return self.u(u0, t, x[..., None]).reshape(batch_size, *out_shape)

    def inference(self, u0, t, x=None, interpolation_method="akima"):
        """
        Evaluate ENO at requested times.

        ENO is a continuous query model rather than a discrete-step model, so no
        autoregressive rollout or interpolation is needed here.
        """
        output_spatial_discretization = u0.shape[1]
        u0 = self._resample_spatial(
            u0,
            self.spatial_discretization,
            interpolation_method=interpolation_method,
        )
        if x is None and output_spatial_discretization != self.spatial_discretization:
            x = self._make_grid(output_spatial_discretization)
        return self(u0, t=t, x=x)

    def u(self, u0, t, x):
        """
        Evaluates the operator net at query points (t, x) for a given initial conditions u0.
        u0: (batch_size, nx)
        t: (batch_size, num_points)
        x: (batch_size, num_points, 1)
        Returns: (batch_size, num_points)
        """

        u0 = jnp.broadcast_to(
            u0[:, None, :, 0], (u0.shape[0], t.shape[-1], self.spatial_discretization)
        )
        t = t[..., None]

        return self.operator_net(jnp.concatenate([u0, t, x], axis=-1))

    def u_t(self, u0, t, x):
        """
        Evaluates the time derivative of u at query points (t, x) for a given initial condition u.
        u0: (batch_size, nx)
        t: (batch_size, query_points)
        x: (batch_size, query_points, 1)
        Returns: (batch_size, query_points, 1)
        """
        return nnx.grad(lambda t, model: jnp.sum(ENO_1D.u(model, u0, t, x)))(t, self)[...,None]

    def u_x(self, u0, t, x):
        """
        Evaluates the time derivative of u at query points (t, x) for a given initial condition u.
        u0: (batch_size, nx)
        t: (batch_size, query_points)
        x: (batch_size, query_points, 1)
        Returns: (batch_size, query_points, 1, 1)
        """
        return nnx.grad(lambda x, model: jnp.sum(ENO_1D.u(model, u0, t, x)))(x, self)[..., None]

    def F(self, u, u_x):
        """
        u: (batch_size, num_points)
        u_x: (batch_size, num_points)
        Returns: (batch_size, num_points)
        """
        return self.energy_net(jnp.concatenate([u, u_x[...,0]], -1))

    def G_H_du(self, u0, t, x):
        """
        Evaluates G(H_du) (the RHS of the Hamiltonian PDE) at a single query point (t, x) for a given initial condition u0.
        u0: (batch_size, spatial_discretization)
        t: (query_points,)
        x: (query_points,1)
        Returns: (batch_size, query_points)
        """

        def u(x, model):
            return ENO_1D.u(model, u0, t, x)

        def u_x(x, model):
            return ENO_1D.u_x(model, u0, t, x)

        F_du = nnx.grad(lambda u, u_x, model: ENO_1D.F(model, u, u_x).sum())
        F_du_x = nnx.grad(lambda u_x, u, model: ENO_1D.F(model, u, u_x).sum())
        F_du_x_dx = nnx.grad(
            lambda x, model: F_du_x(u_x(x, model), u(x, model), model).sum()
        )

        def H_du(x, model):
            return (F_du(u(x, model), u_x(x, model), model) - F_du_x_dx(x, model)).sum()

        return self.G(H_du)(x, self)
