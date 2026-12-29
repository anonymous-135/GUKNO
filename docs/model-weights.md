# Model weights and precision

## Numerical precision

Importing `gukno` makes JAX multiply matrices at full float32 precision
(`jax_default_matmul_precision="highest"`). By default some GPUs use a less
precise format, which in our tests gave errors near 1e-3 in the autoencoder
inverse. Set `JAX_DEFAULT_MATMUL_PRECISION` to override this.

## Model weights

Training writes each model to `models/` as:

| File | Contents |
| --- | --- |
| `<name>.safetensors` | All parameters and fixed arrays |
| `<name>.json` | Model configuration, time step, git commit, library versions and matrix precision |
| `<name>.reference.safetensors` | A fixed input and the model's predictions for it |
| `<name>.pkl` | The pickled model, for local use only. Do not distribute it |

To use a model, install with `uv sync` and place the first three files in `models/`.
`bash download_models.sh` does this for the [released models](https://doi.org/10.5281/zenodo.25755571),
whose metadata leaves out the git commit. `examples/results.py` then uses them.
Loading rebuilds the model, recomputes the reference predictions and fails if
they differ:

```python
from examples.utils.model_io import load_model_export

model = load_model_export("models/<name>.json")
```

The safetensors files can also be read by NumPy, PyTorch and other libraries,
but running the model needs this code.

To run a trained model with JAX alone, create a `jax.export` file with a fixed
number of steps and batch size:

```bash
uv run python scripts/export_model.py models/<name>.json --num_steps 64
```

```python
from jax import export  # also requires flatbuffers

with open("models/<name>.jaxexport", "rb") as file:
    rollout = export.deserialize(bytearray(file.read()))
predictions = rollout.call(u0)  # u0: (batch, *space, channels)
```

Only load `.jaxexport` files you trust. JAX guarantees loading them with newer
releases for a limited time only, so keep the safetensors files for archiving.
