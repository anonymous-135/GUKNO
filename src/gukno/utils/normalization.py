from flax import nnx
from jax import numpy as jnp
# All normalizations follow the form of x_s = (x-b)/a, or x = x_s * a + b

class Rescaler(nnx.Module):
    """Standardizes data to the range [-1, 1].
    We write this as x_s = (x-b)/a"""
    def __init__(self, x = None, from_range = [None, None], to_range = [-1, 1]):
        if x is not None:
            from_range = [jnp.min(x).item(), jnp.max(x).item()]

        self.a = (from_range[1] - from_range[0])/(to_range[1] - to_range[0])
        self.b = from_range[0] - to_range[0] * self.a
        
    def encode(self, x):
        return (x - self.b) / self.a

    def decode(self, x):
        return x * self.a + self.b

class ZScoreStandardizer(nnx.Module):
    """Standardizes data to follow a Gaussian distribution, with mean 0 and std 1."""
    def __init__(self, x = None, mean=None, std=None, eps=1e-5):
        if x is not None:
            mean = jnp.mean(x).item()
            std = jnp.std(x).item()
        self.a = std + eps
        self.b = mean

    def encode(self, x):
        return (x - self.b) / self.a

    def decode(self, x):
        return x * self.a + self.b

class IdentityNormalizer(nnx.Module):
    def __init__(self):
        self.a = 1.0
        self.b = 0.0

        self.encode = lambda x: x
        self.decode = lambda x: x