from flax import nnx
import jax.numpy as jnp
from jax import random

class RationalQuadraticSpline(nnx.Module):
    def __init__(self, bins = 8, range = 3., *, rngs):
        self.bins = bins
        self.range = range

        self.theta = nnx.Variable(random.normal(nnx.Rngs(2).params(), (3*self.bins-1)))

    def setup(self):
        theta_i_w = self.theta[:self.bins]
        theta_i_h = self.theta[self.bins:2*self.bins]
        theta_i_d = self.theta[2*self.bins:]

        bin_widths = nnx.softmax(theta_i_w)*2*self.range
        bin_heights = nnx.softmax(theta_i_h)*2*self.range
        derivatives = nnx.softplus(theta_i_d)+1e-3

        knots_x = jnp.concatenate((jnp.array([0]), jnp.cumsum(bin_widths)))-self.range
        knots_y = jnp.concatenate((jnp.array([0]), jnp.cumsum(bin_heights)))-self.range

        slopes = bin_heights/bin_widths
        derivative_sum = derivatives[1:] + derivatives[:-1]
        return knots_x, knots_y, bin_widths, bin_heights, slopes, derivatives, derivative_sum

    def spline(self, x):
        knots_x, knots_y, bin_widths, bin_heights, slopes, derivatives, derivative_sum = self.setup()

        idx = jnp.searchsorted(knots_x, x, method = "scan_unrolled") - 1
        xi = (x - knots_x[idx]) / bin_widths[idx]
        eta = xi * (1 - xi)
        return knots_y[idx] + bin_heights[idx] * (slopes[idx] * xi**2 + derivatives[idx] * eta) / (slopes[idx] + (derivative_sum[idx] - 2 * slopes[idx]) * eta)

    def spline_inv(self, y):
        knots_x, knots_y, bin_widths, bin_heights, slopes, derivatives, derivative_sum = self.setup()

        idx = jnp.searchsorted(knots_y, y, method = "scan_unrolled") - 1

        a = bin_heights[idx]*(slopes[idx]-derivatives[idx]) + (y-knots_y[idx])*(derivative_sum[idx]-2*slopes[idx])
        b = bin_heights[idx]*derivatives[idx] - (y-knots_y[idx])*(derivative_sum[idx]-2*slopes[idx])
        c = - slopes[idx]*(y-knots_y[idx])

        xi = 2*c/(-b-jnp.sqrt(b**2-4*a*c))

        return knots_x[idx] + bin_widths[idx] * xi

    def inverse(self, y):
        return jnp.where((y < -self.range) | (y > self.range), y, self.spline_inv(y))

    def __call__(self, x):
        return jnp.where((x < -self.range) | (x > self.range), x, self.spline(x))
    
