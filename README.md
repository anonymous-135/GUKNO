<div align="center">

# GUKNO

**Koopman neural operators with structure-preserving latent evolution**

[![Data](https://img.shields.io/badge/data-10.5281%2Fzenodo.25494720-1f6feb)](https://doi.org/10.5281/zenodo.25494720)
[![Models](https://img.shields.io/badge/models-10.5281%2Fzenodo.25755571-8250df)](https://doi.org/10.5281/zenodo.25755571)
[![Python](https://img.shields.io/badge/python-3.12-3776ab?logo=python&logoColor=white)](pyproject.toml)
[![License](https://img.shields.io/badge/license-MIT-2da44e)](LICENSE)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/predictions_dark.webp">
  <img src="docs/figures/predictions_light.webp" width="100%" alt="Animated GUKNO predictions and reference solutions for the KdV, NLS (real and imaginary part) and ZK equations">
</picture>

<sub>Predictions from the initial state alone, for an unseen test trajectory. Dashed: reference solution.<br>
Trained on 64 points per axis; shown at 512 (KdV, NLS) and 128 × 128 (ZK).</sub>

</div>

The **G-unitary Koopman neural operator** (GUKNO) is a learned time integrator for
measure-preserving PDEs, such as Hamiltonian ones. It is written in
[JAX](https://docs.jax.dev) and [Flax NNX](https://flax.readthedocs.io).

1. **Lift:** an injective neural operator maps the state to latent functions.
2. **Evolve:** one *G*-unitary Koopman matrix advances them to any time *t*, pointwise in space.
3. **Project:** a left inverse maps back to the state.

Each evolution step conserves the *G*-norm of the latent state at every point in space.
The model is continuous in time and can be evaluated on grids it was not trained on.

## Installation

With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/anonymous-135/GUKNO.git
cd GUKNO
uv sync
```

To use only the model in your own project (Python 3.12.9):
`uv add git+https://github.com/anonymous-135/GUKNO.git`.

## Quickstart

```python
import jax.numpy as jnp
from flax import nnx
from jax import random
from gukno import GUKNO

model = GUKNO(koopman_dim=64, spatial_dims=1, channels=1, dt=1 / 64, rngs=nnx.Rngs(0))
model.eval()

u0 = random.normal(random.key(0), (1, 64, 1))  # (batch, space, channels)

# Equal time steps: 2 blocks of 4 steps of length dt
u = model(u0, koopman_steps=4, repeat_steps=2)  # (1, 8, 64, 1)

# Any times
u = model.inference(u0, t=jnp.array([0.01, 0.05, 0.3]))  # (1, 3, 64, 1)
```

## Trained models

The [trained models](https://doi.org/10.5281/zenodo.25755571) from the paper are available for
GUKNO and all baselines, with three seeds per equation:

```bash
bash download_models.sh          # GUKNO (0.1 GB); --all adds the baselines (1.5 GB in total)
```

```python
from examples.utils.model_io import load_model_export

model = load_model_export("models/gukno_kdv_seed0.json")  # or nls, zk; seed0 to seed2
```

## Reproducing the experiments

**1. Download the data.** The [datasets](https://doi.org/10.5281/zenodo.25494720) cover three equations:

| | Equation | Space | Download |
| --- | --- | --- | --- |
| `kdv` | Korteweg–de Vries | 1D | 0.3 GB |
| `nls` | Nonlinear Schrödinger (complex) | 1D | 0.6 GB |
| `zk` | Zakharov–Kuznetsov | 2D | 56 GB |

```bash
bash download_data.sh --kdv --nls   # add --zk for the 2D data
```

To generate the data yourself, install the solver
[jax-irk](https://github.com/anonymous-135/jax-irk) and run the scripts in
[`generate_data/`](generate_data).

**2. Train a model** with `uv run <problem> <model>`:

```bash
uv run kdv gukno --seed 0 --gpu 0
```

The baselines are `fno_stepper`, `hnko`, `kno`, `eno` and `unet_stepper`. Add `--help` to see all options.

**3. Load it.** Trained models are saved in `models/` as safetensors files:

```python
from examples.utils.model_io import load_model_export

model = load_model_export("models/<name>.json")
```

See [model weights and precision](docs/model-weights.md) for the file format and for
exporting a model that runs with JAX alone.

## Repository

| | |
| --- | --- |
| [`src/gukno/`](src/gukno) | The model, losses and training loop |
| [`baselines/`](baselines) | FNO, HNKO, KNO, ENO and U-Net |
| [`configs/`](configs) | Model configurations and ablations |
| [`examples/`](examples) | Training, data loading and evaluation |
| [`generate_data/`](generate_data) | Numerical solvers behind the datasets |
| [`scripts/`](scripts) | Baseline sweeps, evaluation, model export and the animation above |

## License

The code is released under the [MIT License](LICENSE), and the datasets under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
