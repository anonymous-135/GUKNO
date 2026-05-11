# GUKNO (G-unitary Koopman neural operator)

The model is implemented using <img src="https://docs.jax.dev/en/latest/_static/jax_logo_250px.png" width="15">JAX and <img src="https://flax.readthedocs.io/en/stable/_static/flax.png" width="15">Flax NNX.

## Repository layout

```
.
├── src/gukno/                 # importable Python package
│   ├── matrices/              # Stiefel, unitary/orthogonal, Cholesky, skew structures
│   ├── networks/              # GUKNO, iGUKNO, FNO blocks, autoencoders, embeddings
│   ├── loss_fns/              # loss functions for GUKNO and related models
│   ├── training/              # shared training loop
│   └── utils/                 # optimizers, checkpointing, schedulers, metrics, plotting
├── configs/                   # ml_collections configs and ablations
│   └── ablations/
├── examples/                  # experiment entrypoints and problem-specific utilities
│   ├── train.py               # universal training entrypoint
│   ├── ce/                    # Compressible Euler dataloaders/statistics
│   ├── kdv/                   # Korteweg-de Vries dataloaders/statistics
│   ├── nls/                   # Nonlinear Schrodinger dataloaders/statistics
│   ├── sw/                    # Shallow Water dataloaders/statistics
│   ├── zk/                    # Zakharov-Kuznetsov dataloaders/statistics
│   └── utils/                 # argument parsing, model factories, evaluation helpers
├── baselines/                 # baseline model implementations and losses
├── generate_data/             # PDE dataset generation scripts
├── data/                      # local datasets, ignored by git
├── models/                    # saved model artifacts, ignored by git
├── outputs/                   # generated run outputs, ignored by git
├── docs/                      # repository notes
├── pyproject.toml             # package metadata, dependencies, CLI scripts
├── uv.lock                    # locked uv environment
└── README.md
```

### Experiment layout

Training is launched through one shared script, either directly or via the CLI shortcuts in `pyproject.toml`:

```bash
uv run <problem> <model> [options]
```

Supported problems are `kdv`, `nls`, `zk`. Supported model names include `gukno`, `igukno`, `fno_stepper`, `hnko`, `eno`, and `pdetransformer` (only for 2D problems).

Keep source code and configs in version control. Keep datasets and generated artifacts such as checkpoints, plots, tables, wandb logs, and saved model files in gitignored output directories.

## Installation

If you only want to use GUKNO as a Python library in your own project, first install uv, then run
```bash
uv add git+https://github.com/anonymous-135/GUKNO.git # to be updated
```
(you may also use pip).

This installs the package from `src/gukno`. It does not provide a local research workspace with the repository `examples/` and `data/` directories laid out for running the paper scripts.

If you want to run the provided training scripts from `examples/`, clone the repository instead:

```bash
git clone https://github.com/anonymous-135/GUKNO.git # to be updated
cd GUKNO
uv sync
```

Then keep datasets under `data/` and run experiments from the repository root.

## Quickstart

```python
import jax.numpy as jnp
from jax import random
from flax import nnx
from gukno import GUKNO

rngs = nnx.Rngs(params=0, dropout=1)
model = GUKNO(
    koopman_dim=84,
    spatial_dims=1,
    channels=1,
    rngs=rngs,
)
model.eval()

u0 = random.normal(random.key(0), (1, 64, 1))
```
There are two distinct ways of genereating predictions with GUKNO.
The first way is to use the equidistant time step prediction.
The koopman_steps argument specifies how many steps to apply the Koopman operator before decoding,
and the repeat_steps argument specifies how many times to repeat this process.
The argument dt specifies the time step between each application of the Koopman operator.
If the temporal domain is equispaced, this method is preferred as it is more efficient.
```python
prediction1 = model(u0, koopman_steps=4, repeat_steps=2, dt = 1.) # shape (1, 8, 64, 1)
```
The second way is to use the inference method, which does not assume that the temporal domain is equispaced, and can therefore be used for arbitrary time points.
```python
prediction2 = model.inference(u0, t = random.uniform(random.key(0), (10,)))
```
When the temporal domain is equispaced, the two methods should give the same result.
The optional argument dt_koop specifies the maximum time step one can take in the latent space, i.e. `dt_koop = dt * koopman_steps`.
```python
prediction3 = model.inference(u0, t = jnp.arange(1, 9, dtype=jnp.float32), dt_koop = 4.)
assert jnp.allclose(prediction1, prediction3)
```

## Examples

To run the examples, you should first clone this repository.

### Download datasets

The data generated for this paper (1D Nonlinear Schrödinger, Korteweg—de Vries and Zakharov—Kuznetsov) is publicly available at https://doi.org/10.5281/zenodo.19974502.
Download the data and place it in the same folder as the repository:

```bash
bash download_data.sh --kdv --nls --zk
```

### Download model weights

Instructions coming.

### Training models

All experiments from the paper live in `examples/`.

To run them as documented below, use a cloned repository, with data placed in the `data/` directory.

From the repository root, run:

```bash
uv run <problem> <model>
```

To view possible configurations, you can add the argument `--help`.

### Evaluating on pretrained models

Instructions coming.

## License

The project is licensed under the MIT License (see `LICENSE`).
