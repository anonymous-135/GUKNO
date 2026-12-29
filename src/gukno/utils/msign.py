"""
The polar express algorithm for the matrix sign function, adapted from
https://github.com/thinking-machines-lab/manifolds/blob/main/src/msign.py, Jeremy Bernstein
for JAX. 
"""

from chex import assert_rank
import jax
import jax.numpy as jnp
from functools import partial

ABC_LIST: list[tuple[float, float, float]] = [
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),
]

# safety factor for numerical stability (but exclude last polynomial)
ABC_LIST_STABLE: list[tuple[float, float, float]] = [
    (a / 1.01, b / 1.01**3, c / 1.01**5) for (a, b, c) in ABC_LIST[:-1]
] + [ABC_LIST[-1]]

# float32, not bfloat16: bfloat16 rounded e.g. 8.287 to 8.1875. After the 10
# default steps the polar factor is the same to ~1e-7 either way.
ABC_ARRAY_STABLE = jnp.asarray(ABC_LIST_STABLE, dtype=jnp.float32)

@partial(jax.jit, static_argnames=["steps", "eps"])
def msign(g: jnp.ndarray, steps: int = 10, eps: float = 1e-6) -> jnp.ndarray:
    """
    Polar Express algorithm for the matrix sign function:
    https://arxiv.org/abs/2505.16932
    """
    assert_rank(g, 2) #todo: batched version?
    should_transpose: bool = g.shape[-2] > g.shape[-1]

    x = g#.astype(jnp.bfloat16)
    if should_transpose:
        x = x.mT

    norm = jnp.linalg.norm(x, axis=(-2, -1), keepdims=True)
    x = x / (norm * 1.01 + eps)

    def body(x_cur: jnp.ndarray, coeffs: jnp.ndarray) -> tuple[jnp.ndarray, None]:
        a, b, c = coeffs
        s = x_cur @ x_cur.mT.conj()

        y = c*s

        idxs = jnp.diag_indices_from(y)
        y = y.at[idxs].add(b)
        y = y @ s
        y = y.at[idxs].add(a)


        # Compute x <- (a I + (b I + c S) S) x without in-place ops.
        #eye = jnp.eye(s.shape[-1], dtype=s.dtype)
        #eye = eye.reshape((1,) * (s.ndim - 2) + eye.shape)
        #y = c * s + b * eye
        #y = y @ s + a * eye
        x_next = y @ x_cur
        return x_next, None

    x, _ = jax.lax.scan(body, x, ABC_ARRAY_STABLE, unroll=0)

    x, _ = jax.lax.scan(lambda x_cur, _ : body(x_cur, ABC_ARRAY_STABLE[-1]), x, length = steps-8, unroll=0)

    #x = jax.lax.fori_loop(0, steps, body, x)

    if should_transpose:
        x = x.mT
    x = jnp.nan_to_num(x)
    return x