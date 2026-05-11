import jax
import jax.numpy as jnp

@jax.jit
def soft_leaky_relu(x, alpha = 0.3):
    a = 0.25*(1-alpha)
    b = 0.5*(1+alpha)
    c = a
    return jnp.piecewise(
        x, 
        [x < -1, x > 1], 
        [
            lambda x : alpha*x, 
            lambda x : x, 
            lambda x : jnp.polyval(jnp.array([a, b, c]), x)
        ]
    )

@jax.jit
def soft_leaky_relu_inv(x, alpha = 0.3):
    a = 0.25*(1-alpha)
    b = 0.5*(1+alpha)
    c = a
    return jnp.piecewise(
        x, 
        [x < -alpha, x > 1], 
        [
            lambda x : 1/alpha*x, 
            lambda x : x, 
            lambda x : 2*(c-x)/(-b-jnp.sqrt(b**2-4*a*(c-x)))
        ]
    )