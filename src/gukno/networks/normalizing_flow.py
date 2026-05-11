from flax import nnx
import jax.numpy as jnp
from jax.scipy.stats.norm import logpdf

from gukno.utils.soft_leaky_relu import soft_leaky_relu, soft_leaky_relu_inv
from .injective import InjectiveNetwork


class CouplingLayerNLSq(nnx.Module): #Nonlinear square
    def __init__(
            self,
            network,
            split_merge_1=False,
            activation=False,
            epsilon = 1e-4, # Stabilization factor for scaling
            positive_map = "softplus",
            param_dtype=jnp.float32, # Data type for parameters
            stabilize = True,
            *,
            rngs
        ):

        self.activation = soft_leaky_relu if activation else nnx.identity
        self.activation_inv = soft_leaky_relu_inv if activation else nnx.identity

        self.network1 = network(rngs)
        self.network2 = network(rngs)
        self.network3 = network(rngs)
        self.network4 = network(rngs)
        self.network5 = network(rngs)

        self.split = split_1 if split_merge_1 else split_2
        self.merge = merge_1 if split_merge_1 else merge_2

        self.clamp = clamp if stabilize else nnx.identity

        #self.b_scaling_factor = nnx.Param(jnp.zeros(channels, dtype=param_dtype))
        #self.d_scaling_factor = nnx.Param(jnp.zeros(channels, dtype=param_dtype))

        self.positive_map = jnp.exp if (positive_map == "exp") else nnx.softplus

    def encode(self, z):
        z1, z2 = self.split(z)
        a = self.network1(z1)
        b = self.network2(z1)
        c = self.network3(z1)
        d = self.network4(z1)
        g = self.network5(z1)

        #b_fac = self.positive_map(self.b_scaling_factor)
        #b = self.positive_map(nnx.tanh(b / b_fac) * b_fac)
        #d_fac = self.positive_map(self.d_scaling_factor)
        #d = self.positive_map(nnx.tanh(d / d_fac) * d_fac)

        #b = jnp.exp(b)
        #d = jnp.exp(d)

        #b = nnx.softplus(b) + 1e-4
        #d = nnx.softplus(d) + 1e-4

        b = self.positive_map(self.clamp(b))
        d = self.positive_map(self.clamp(d))

        c = 1.46*b*jnp.tanh(c)/d # factor from 8*sqrt(3)*0.9/9 to ensure bijectivity

        z2 = a+ b*z2 + c/(1+ (d*z2 + g)**2)

        z = self.merge(z1, z2)
        z = self.activation(z) # Apply optional activation function
        return z

    def decode(self, z):
        z = self.activation_inv(z)
        z1, z2 = self.split(z)
        a = self.network1(z1)
        b = self.network2(z1)
        c = self.network3(z1)
        d = self.network4(z1)
        g = self.network5(z1)

        #b_fac = self.positive_map(self.b_scaling_factor)
        #b = self.positive_map(nnx.tanh(b / b_fac) * b_fac)
        #d_fac = self.positive_map(self.d_scaling_factor)
        #d = self.positive_map(nnx.tanh(d / d_fac) * d_fac)

        b = self.positive_map(self.clamp(b))
        d = self.positive_map(self.clamp(d))


        #b = jnp.exp(b)
        #d = jnp.exp(d)

        #b = nnx.softplus(b) + 1e-4
        #d = nnx.softplus(d) + 1e-4

        c = 1.46*b*jnp.tanh(c)/d # factor from 8*sqrt(3)*0.9/9 to ensure bijectivity

        aa = -b*d**2
        bb = (z2-a)*d**2 - 2*b*d*g
        cc = (z2-a)*2*d*g - b*(1+g**2)
        dd = (z2-a)*(1+g**2) - c

        p = (3*aa*cc - bb**2)/(3*aa**2)
        q = (2*bb**3 - 9*aa*bb*cc + 27*aa**2*dd)/(27*aa**3)

        t = -2*jnp.abs(q)/q*jnp.sqrt(jnp.abs(p)/3)
        inter_term1 = -3*jnp.abs(q)/(2*p)*jnp.sqrt(3/jnp.abs(p))
        inter_term2 = 1/3*jnp.arccosh(jnp.abs(inter_term1-1)+1)
        t = t*jnp.cosh(inter_term2)

        tpos = -2*jnp.sqrt(jnp.abs(p)/3)
        inter_term1 = 3*q/(2*p)*jnp.sqrt(3/jnp.abs(p))
        inter_term2 = 1/3*jnp.arcsinh(inter_term1)
        tpos = tpos*jnp.sinh(inter_term2)

        t = jnp.where(p > 0, tpos, t)# t.at[p > 0].set(tpos[p > 0])
        z2 = t - bb/(3*aa)
        z = self.merge(z1, z2)
        return z

class CouplingLayerAffine(nnx.Module):
    def __init__(
            self,
            network,
            split_merge_1=False,
            activation=False,
            positive_map = "softplus", # to ensure positivity
            param_dtype=jnp.float32, # Data type for parameters
            stabilize=True,
            *,
            rngs
        ):

        self.network1 = network(rngs)
        self.network2 = network(rngs)

        self.activation = soft_leaky_relu if activation else nnx.identity
        self.activation_inv = soft_leaky_relu_inv if activation else nnx.identity

        self.split = split_1 if split_merge_1 else split_2
        self.merge = merge_1 if split_merge_1 else merge_2

        self.positive_map = jnp.exp if positive_map == "exp" else nnx.softplus
        self.reciprocal = (lambda x : jnp.exp(-x)) if positive_map == "exp" else (lambda x : 1/nnx.softplus(x))

        self.clamp = clamp if stabilize else nnx.identity

    def encode(self, z):
        z1, z2 = self.split(z)
        s = self.network1(z1)
        t = self.network2(z1)

        # Affine transformation
        z2 = z2 * self.positive_map(self.clamp(s)) + t

        z = self.merge(z1, z2)
        z = self.activation(z) # Apply optional activation function
        return z

    def decode(self, z):
        z = self.activation_inv(z)
        z1, z2 = self.split(z)

        s = self.network1(z1)
        t = self.network2(z1)

        # Affine transformation
        z2 = (z2-t)*self.reciprocal(self.clamp(s))

        z = self.merge(z1, z2)
        return z

    def encode_and_ldj(self, z, ldj):
        z1, z2 = self.split(z)
        nn_out = self.network(z1)
        s, t = jnp.split(nn_out, 2, axis=-1)

        # Stabilize scaling output
        s_fac = jnp.exp(self.scaling_factor.value)
        s = nnx.tanh(s / s_fac) * s_fac

        # Affine transformation
        z2 = (z2 + t) * jnp.exp(s)
        ldj = ldj + s.sum(axis=tuple(range(1, s.ndim)))

        z = self.merge(z1, z2)
        return z, ldj

    def decode_and_ldj(self, z, ldj):
        z1, z2 = self.split(z)
        nn_out = self.network(z1)
        s, t = jnp.split(nn_out, 2, axis=-1)

        # Stabilize scaling output
        s_fac = jnp.exp(self.scaling_factor.value)
        s = nnx.tanh(s / s_fac) * s_fac

        # Affine transformation
        z2 = (z2 * jnp.exp(-s)) - t
        ldj = ldj - s.sum(axis=tuple(range(1, s.ndim)))

        z = self.merge(z1, z2)
        return z, ldj

def clamp(s):
    alpha=1.9
    return 2*alpha/jnp.pi*jnp.arctan(s/alpha)

class CouplingLayerIFNO(nnx.Module):
    def __init__(
            self,
            network,
            split_merge_1=False,
            activation=False,
            positive_map = "softplus", # to ensure positivity
            stabilize = True,
            param_dtype=jnp.float32, # Data type for parameters
            *, rngs
        ):

        #self.rqs = RationalQuadraticSpline(rngs=nnx.Rngs(2), bins=3, range=3.)

        self.activation = self.rqs if activation else nnx.identity
        self.activation_inv = self.rqs.inverse if activation else nnx.identity

        self.network = network(rngs)
        #self.stabilize = nnx.tanh if stabilize else nnx.identity

        self.split = split_1 if split_merge_1 else split_2
        self.merge = merge_1 if split_merge_1 else merge_2


        self.positive_map = jnp.exp if (positive_map == "exp") else nnx.softplus
        self.reciprocal = (lambda x : jnp.exp(-x)) if positive_map == "exp" else (lambda x : 1/nnx.softplus(x))

        self.clamp = clamp if stabilize else nnx.identity

    def encode(self, z):
        a, b = self.split(z)

        c = a * self.positive_map(self.clamp(self.network(b)))
        d = b * self.positive_map(self.clamp(self.network(c)))

        z = self.merge(c, d)
        z = self.activation(z) # Apply optional activation function
        return z

    def decode(self, z):
        z = self.activation_inv(z)
        c, d = self.split(z)

        b = d * self.reciprocal(self.clamp(self.network(c)))
        a = c * self.reciprocal(self.clamp(self.network(b)))

        z = self.merge(a, b)
        return z

class NormalizingFlow(nnx.Module):
    """Normalizing Flow as a stack of invertible coupling layers."""
    def __init__(
        self,
        create_network,
        d_in,
        channels,
        num_layers,
        *,
        stabilize = True,
        activation = False, # optionally pass an invertible activation function here
        coupling_layer = "ifno",
        positive_map = "softplus",
        d_seq = None,
        param_dtype=jnp.float32, # Data type for parameters
        rngs,
        ):

        if coupling_layer == "nlsq":
            self.blocks = [
                CouplingLayerNLSq(
                    create_network,
                    split_merge_1 = i % 2, # alternate splitting/merging scheme
                    activation = False if (i == num_layers - 1) else activation, # no activation in last layer
                    param_dtype=param_dtype,
                    rngs = rngs,
                    positive_map = positive_map,
                    stabilize=stabilize,
                ) for i in range(num_layers)
            ]
        elif coupling_layer == "affine":
            self.blocks = [
                CouplingLayerAffine(
                    create_network,
                    split_merge_1 = i % 2, # alternate splitting/merging scheme
                    activation = False if (i == num_layers - 1) else activation, # no activation in last layer
                    param_dtype=param_dtype,
                    rngs=rngs,
                    stabilize=stabilize,
                    positive_map=positive_map,
                ) for i in range(num_layers)
            ]
        elif coupling_layer == "ifno":
            self.blocks = nnx.List([
                CouplingLayerIFNO(
                    create_network,
                    split_merge_1 = i % 2, # alternate splitting/merging scheme
                    activation = False if (i == num_layers - 1) else activation, # no activation in last layer
                    param_dtype=param_dtype,
                    rngs=rngs,
                    stabilize=stabilize,
                    positive_map=positive_map,
                ) for i in range(num_layers)
            ])
        else:
            raise ValueError(f"Unknown coupling layer type: {coupling_layer}")

        d_seq = d_seq or (d_in, channels+d_in//2, channels*2)
        self.lift_project = InjectiveNetwork(d_seq, rngs = rngs)

        self.num_layers = num_layers

    def __call__(self, v, reverse=False):
        if reverse:
            return self.decode(v)
        else:
            return self.encode(v)

    def encode(self, v):
        v = self.lift_project.encode(v)
        for layer in self.blocks:
            v = layer.encode(v)
        return v

    def decode(self, v):
        for layer in reversed(self.blocks):
            v = layer.decode(v)
        v = self.lift_project.decode(v)
        return v

    def encode_and_ldj(self, v):
        ldj = jnp.zeros(len(v))
        for layer in self.blocks:
            v, ldj = layer(v, ldj)
        return v, ldj

    def decode_and_ldj(self, v):
        ldj = jnp.zeros(len(v))
        for layer in self.blocks[::-1]:
            v, ldj = layer(v, ldj, reverse=True)
        return v, ldj

    def negative_log_likelihood(self, v):
        """
        Given a batch of images, return the likelihood of those.
        If return_ll is True, this function returns the log likelihood of the input.
        Otherwise, the ouptut metric is bits per dimension (scaled negative log likelihood)
        """
        z, ldj = self.encode(v)
        log_pz = logpdf(z).sum(axis=tuple(range(1, z.ndim)))
        log_px = ldj + log_pz
        nll = -log_px
        # Calculating bits per dimension
        #bpd = (nll * jnp.log2(jnp.exp(1)) / jnp.prod(v.shape[1:])).mean()
        return nll  #(log_px if return_ll else bpd)


def split_1(z):
    return reversed(jnp.split(z, 2, axis=-1))

def merge_1(z1, z2):
    return jnp.concatenate([z2, z1], axis=-1)

def split_2(z):
    return jnp.split(z, 2, axis=-1)

def merge_2(z1, z2):
    return jnp.concatenate([z1, z2], axis=-1)