import jax.numpy as jnp
from flax import nnx

class RBF(nnx.Module):
    def __init__(self, Nw=20, init='triangle', sigma=0.1, vmin=0.0, vmax=1.0):
        self.sigma = sigma
        if init == 'triangle':
            w_init = jnp.maximum(1 - jnp.abs(jnp.linspace(-1, 1, Nw)), 0)
        elif init == 'linear':
            w_init = jnp.linspace(-1, 1, Nw)
        elif init == 'abs':
            w_init = jnp.abs(jnp.linspace(-1, 1, Nw))
        else:
            w_init = jnp.ones(Nw)

        self.w = nnx.Param(w_init)
        self.mu = jnp.linspace(vmin, vmax, Nw)

    def __call__(self, xx):
        return jnp.dot(jnp.exp(-(xx.flatten()[:, None] - self.mu[None, :]) ** 2 / (2 * self.sigma ** 2)), self.w.value).reshape(xx.shape)
    
class PolarRBF(nnx.Module):
    def __init__(self, Nw=20, init_magn='triangle', init_phase="linear", sigma_magn=1, sigma_phase=1/jnp.sqrt(2)):
        self.magn = RBF(Nw, init=init_magn, sigma=sigma_magn, vmin=0.0, vmax=1.0)
        self.phase = RBF(Nw, init=init_phase, sigma=sigma_phase, vmin=-4, vmax=4)

    def __call__(self, x):
        return self.magn(jnp.abs(x)) * jnp.exp(1j * self.phase(jnp.angle(x)))

class ModGelu(nnx.Module):
    def __init__(self, b = 0.5):
        self.b = nnx.Param(jnp.array([b]))
    def __call__(self, x):
        return nnx.gelu(jnp.abs(x) - self.b.value) * jnp.exp(1j * jnp.angle(x))
    
def mod_gelu(x):
    b = 0.5 # bias is not learnable here !
    return nnx.gelu(jnp.abs(x) - b) * jnp.exp(1j * jnp.angle(x))
    
def c_gelu(x):
    return nnx.gelu(x.real) + 1j * nnx.gelu(x.imag)

def gelu(x):
    if jnp.issubdtype(x.dtype, jnp.complexfloating):
        return nnx.gelu(x.real) + 1j * nnx.gelu(x.imag)
    else:
        return nnx.gelu(x)

def get_activation_fn(name):
    activation_fn = {
        "gelu": gelu,
        "swish": nnx.swish,
        "sigmoid": nnx.sigmoid,
        "tanh": jnp.tanh,
        "sin": jnp.sin,
        "c_gelu": c_gelu,
        "mod_gelu": mod_gelu,
    }
    return activation_fn[name]