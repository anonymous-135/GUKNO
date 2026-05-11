#from quadax import simpson

def integrate(integrand, axis = (-1,), method="riemann", dx=None, periodic=True, keepdims=False):
    if method == "riemann":
        if dx is None:
            return integrand.mean(axis, keepdims=keepdims) # assume L=1
        if isinstance(axis, int):
            axis = (axis,)
        return dx**len(axis) * integrand.sum(axis, keepdims=keepdims)
    """
    if method == "simpson":
        if isinstance(axis, int):
            axis = (axis,)
        if dx is None:
            dx = 1/integrand.shape[axis[0]]
        for i in range(len(axis)):
            ax = axis[i]
            if periodic:
                integrand = jnp.concatenate((integrand,jnp.expand_dims(jnp.take(integrand, 0, ax), ax)), ax)
            integrand = jnp.expand_dims(simpson(integrand, dx=dx, axis=ax), axis=ax)
        if keepdims:
            return integrand
        else:
            return jnp.squeeze(integrand, axis)
    raise ValueError("Invalid method. Choose 'riemann' or 'simpson'.")
    """