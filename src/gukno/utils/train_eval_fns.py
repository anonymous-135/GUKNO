from flax import nnx
import jax
import optax
import jax.numpy as jnp
import chex

def get_train_eval(loss_fn):
    @nnx.jit
    @chex.assert_max_traces(1)
    def train_step(
        model : nnx.Module,
        optimizer: nnx.Optimizer,
        metrics: nnx.Metric,
        grad_norm: nnx.Metric,
        rng,
        batch,
        ):
        (total_loss, (loss_terms, logged_metrics)), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model, batch, rng=rng)
        grads = jax.tree.map(jnp.conj, grads)
        metrics.update(**logged_metrics)
        grad_norm.update(grad_norm=optax.global_norm(grads))
        optimizer.update(model, grads)

    @nnx.jit
    @chex.assert_max_traces(1)
    def eval_step(
        model: nnx.Module,
        metrics: nnx.Metric,
        rng,
        batch,
        ):
        total_loss, (loss_terms, logged_metrics) = loss_fn(model, batch, rng=rng)
        metrics.update(**logged_metrics)

    return train_step, eval_step
