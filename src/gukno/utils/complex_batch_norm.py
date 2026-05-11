from flax import nnx
import jax.numpy as jnp

class ComplexBatchNorm(nnx.Module):
    def __init__(self, channels, eps = 1e-5, momentum = 0.9):
        self.eps = eps
        self.momentum = momentum
        self.mean = nnx.Variable(jnp.zeros((channels, 2,)))
        self.var = nnx.Variable(jnp.stack([jnp.eye(2)/jnp.sqrt(2)] * channels))
        self.deterministic = False  # training mode by default

        self.beta = nnx.Param(jnp.zeros((channels, 2,)))
        self.gamma = nnx.Param(jnp.stack([jnp.eye(2)/jnp.sqrt(2)] * channels))

    def __call__(self, x):
        if self.deterministic:
            mean, var = self.mean.value, self.var.value
        else:
            mean, var = self.compute_stats(x)
            self.mean.value = self.momentum * self.mean.value + (1 - self.momentum) * mean
            self.var.value = self.momentum * self.var.value + (1 - self.momentum) * var
            
        var_inv_sqrt = self.inv_sqrt_2x2(var)

        x_split = jnp.stack((x.real, x.imag), axis=-1)

        out = jnp.einsum('cij,...cj->...ci', var_inv_sqrt, x_split - mean)
        out = jnp.einsum('cij,...cj->...ci', self.gamma.value, out) + self.beta.value

        return out[...,0] + 1j * out[...,1]

    def inv_sqrt_2x2(self, A):
        """
        Compute A^{-1/2} for a batch of 2x2 symmetric positive definite matrices.
        
        Args:
            A: array of shape (N, 2, 2)
        
        Returns:
            A_inv_sqrt: array of shape (N, 2, 2)
        """
        a = A[..., 0, 0]
        b = A[..., 0, 1]  # assuming symmetric, A[:,1,0] = b
        d = A[..., 1, 1]

        s = jnp.sqrt(a*d - b*b)      # sqrt(det(A))
        t = jnp.sqrt(a + d + 2*s)    # sqrt(tr(A) + 2*sqrt(det(A)))

        M00 = (a + s)/t
        M01 = b/t
        M11 = (d + s)/t

        # invert 2x2 matrices
        detM = M00*M11 - M01*M01
        inv00 =  M11/detM
        inv01 = -M01/detM
        inv11 =  M00/detM

        return jnp.stack([
            jnp.stack([inv00, inv01], axis=-1),
            jnp.stack([inv01, inv11], axis=-1)
        ], axis=-2)
    
    def compute_stats(self, x):
        # x: (batch, space, channels)
        axis = tuple(range(x.ndim - 1))  # average over batch and space, but not channels

        # shape (..., channels)
        mean_real = jnp.mean(x.real, axis=axis)
        mean_imag = jnp.mean(x.imag, axis=axis)
        mean = jnp.stack([mean_real, mean_imag], axis=-1)  # (channels, 2)

        xr = x.real - mean_real  # (batch, space, channels)
        xi = x.imag - mean_imag

        # Covariance entries per channel
        Crr = jnp.mean(xr * xr, axis=axis)
        Cri = jnp.mean(xr * xi, axis=axis)
        Cii = jnp.mean(xi * xi, axis=axis)

        var = jnp.stack([
            jnp.stack([Crr, Cri], axis=-1),
            jnp.stack([Cri, Cii], axis=-1)
        ], axis=-2)  # (channels, 2, 2)

        var = var + self.eps * jnp.eye(2)  # add eps to diagonal

        return mean, var