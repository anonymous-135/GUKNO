"""Data-parallel training (batch split over devices with shard_map) and rollout remat.

The multi-device checks run in a subprocess: the number of simulated CPU devices
is fixed when JAX is first imported.
"""

import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _run(code: str, devices: int = 2) -> str:
    env = {
        **os.environ,
        "XLA_FLAGS": f"--xla_force_host_platform_device_count={devices}",
        "JAX_PLATFORMS": "cpu",
        "CUDA_VISIBLE_DEVICES": "",
    }
    completed = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=ROOT, env=env, capture_output=True, text=True, check=False,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    return completed.stdout


_GUKNO_SETUP = """
    import re
    import jax, jax.numpy as jnp, numpy as np
    from flax import nnx
    from examples.utils.problem_specs import get_problem_spec
    from examples.utils.training import (get_loss_fn_for_model, make_dataloaders_fn,
                                         parse_train_args, prepare_config)
    from examples.utils.model_factories import get_model_factory
    from gukno.training.default_curriculum import CurriculumRequest, curriculum_stages, stage_args

    request = CurriculumRequest(problem="kdv", seeds=(0,), gpus=("0",))
    stage = curriculum_stages("kdv", 40_000)[0]
    args, config = parse_train_args(stage_args(request, "dp", stage, 0) + [
        "--dataloader.batch_size", "4", "--wandb.enabled", "false"])
    spec = get_problem_spec("kdv")
    prepare_config(config, args, spec)
    model = get_model_factory("gukno")(spec, config.arch, rngs=nnx.Rngs(params=0, dropout=1))
    loss_fn = get_loss_fn_for_model("gukno")(config)
    batch = jax.tree.map(np.asarray, next(iter(make_dataloaders_fn(spec, "gukno")(config)[0])))
    kwargs = {"weights": dict(config.loss_fn.weights)} if getattr(loss_fn, "requires_weights", False) else {}
    ema = nnx.clone(model) if getattr(loss_fn, "requires_ema_model", False) else None

    def loss_kwargs(rng, ema):
        return {**kwargs, "rng": rng, **({"ema_model": ema} if ema is not None else {})}

    def flat(grads):
        return jnp.concatenate([jnp.ravel(jnp.asarray(x)) for x in jax.tree.leaves(grads)])

    def relative(a, b):
        a, b = flat(a), flat(b)
        return float(jnp.linalg.norm(a - b) / jnp.linalg.norm(a))
"""


def test_sharded_gukno_gradients_match_one_device():
    out = _run(_GUKNO_SETUP + """
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gukno.utils.train_eval_fns import data_parallel_value_and_grad

    @nnx.jit
    def single(model, batch, rng, ema):
        return nnx.value_and_grad(loss_fn, has_aux=True)(model, batch, **loss_kwargs(rng, ema))

    (loss1, _), grads1 = single(model, batch, nnx.Rngs(3), ema)
    mesh = Mesh(np.array(jax.devices()), ("data",))
    for obj in (model, ema):
        if obj is not None:
            nnx.update(obj, jax.device_put(nnx.state(obj), NamedSharding(mesh, P())))
    sharded = jax.device_put(batch, NamedSharding(mesh, P("data")))

    @nnx.jit
    def parallel(model, batch, rng, ema):
        return data_parallel_value_and_grad(loss_fn, mesh, model, batch, **loss_kwargs(rng, ema))

    (loss2, _), grads2 = parallel(model, sharded, nnx.Rngs(3), ema)
    print("loss", abs(float(loss1) - float(loss2)) / abs(float(loss1)))
    print("grads", relative(grads1, grads2))
    hlo = parallel.lower(model, sharded, nnx.Rngs(3), ema).compile().as_text()
    print("allgather", hlo.count("all-gather"))
    """)
    values = dict(line.split() for line in out.strip().splitlines()[-3:])
    assert float(values["loss"]) < 1e-5
    assert float(values["grads"]) < 1e-4
    # The batch is not gathered: each device works on its own samples.
    assert int(values["allgather"]) == 0


def test_rollout_remat_keeps_loss_and_gradients():
    out = _run(_GUKNO_SETUP + """
    config.loss_fn.remat_rollout_blocks = True
    remat_loss = get_loss_fn_for_model("gukno")(config)

    def grad(fn):
        return nnx.jit(lambda m, b, r, e: nnx.value_and_grad(fn, has_aux=True)(m, b, **loss_kwargs(r, e)))(
            model, batch, nnx.Rngs(3), ema)

    (loss1, _), grads1 = grad(loss_fn)
    (loss2, _), grads2 = grad(remat_loss)
    print("loss", abs(float(loss1) - float(loss2)) / abs(float(loss1)))
    print("grads", relative(grads1, grads2))
    """, devices=1)
    values = dict(line.split() for line in out.strip().splitlines()[-2:])
    assert float(values["loss"]) < 1e-6
    assert float(values["grads"]) < 1e-5


_TOY_LOOP = """
    import grain, jax, jax.numpy as jnp, numpy as np
    from flax import nnx
    from ml_collections import ConfigDict
    from gukno.training.loop import train_experiment

    class Model(nnx.Module):
        def __init__(self):
            self.value = nnx.Param(jnp.zeros((3,), jnp.float32))

    def loss(model, batch, rng):
        del rng
        err = jnp.mean(jnp.square(model.value[...][None] - batch))
        return err, ({"prediction": err}, {"total_loss": err})
    loss.metrics = ("total_loss",)

    def loaders(config):
        data = np.arange(96, dtype=np.float32).reshape(32, 3) / 10
        train = grain.MapDataset.source(list(data)).repeat().to_iter_dataset().batch(4)
        val = grain.MapDataset.source(list(data[:4])).to_iter_dataset().batch(4)
        return train, val

    config = ConfigDict({
        "seed": 0, "num_steps": 5, "pickle": False,
        "training": {"log_every_steps": 1000, "data_parallel_devices": DEVICES,
                     "stiefel_projection_every_steps": 0},
        "dataloader": {"batch_size": 4},
        "optim": {"optimizer": "adam", "learning_rate": 0.1, "conjugate_gradients": True,
                  "lr_schedule": "cosine", "warmup_steps": 0, "max_norm": None,
                  "grad_accum_steps": 1},
        "arch": {}, "loss_fn": {},
        "checkpointing": {"enabled": False, "load": False},
        "progress_bar": {"enabled": False, "type": "tqdm"},
        "wandb": {"enabled": False},
    })
    model, _ = train_experiment(config, checkpoint_dir="/nonexistent", run_name="toy",
                                create_model_fn=lambda arch: Model(),
                                create_dataloaders_fn=loaders, get_loss_fn=lambda c: loss)
    print("value", *np.asarray(model.value[...]).tolist())
"""


def test_training_loop_gives_the_same_model_on_one_and_two_devices():
    def final(devices):
        out = _run(_TOY_LOOP.replace("DEVICES", str(devices)), devices=2)
        return [float(v) for v in out.strip().splitlines()[-1].split()[1:]]

    one, two = final(1), final(2)
    assert one == pytest.approx(two, rel=1e-6, abs=1e-6)
    assert any(abs(v) > 1e-3 for v in one)  # it trained


@pytest.mark.parametrize(("devices", "batch", "message"), (
    (2, 5, "not divisible"),
    (4, 4, "devices are visible"),
))
def test_invalid_data_parallel_settings_are_rejected(devices, batch, message):
    code = f"""
    from ml_collections import ConfigDict
    from gukno.training.loop import _data_parallel_mesh
    config = ConfigDict({{"training": {{"data_parallel_devices": {devices}}},
                         "dataloader": {{"batch_size": {batch}}}}})
    try:
        _data_parallel_mesh(config)
    except ValueError as exc:
        print("error", exc)
    """
    assert message in _run(code, devices=2)


def test_two_device_run_resumes_from_its_checkpoint(tmp_path):
    def final(steps, directory, checkpoint):
        code = (_TOY_LOOP.replace("DEVICES", "2")
                .replace('"num_steps": 5', f'"num_steps": {steps}')
                .replace('"checkpointing": {"enabled": False, "load": False}',
                         f'"checkpointing": {{"enabled": {checkpoint}, "load": {checkpoint}, '
                         f'"save_interval_steps": 1}}')
                .replace('checkpoint_dir="/nonexistent"', f'checkpoint_dir="{directory}"'))
        code = "import logging, sys\nlogging.basicConfig(level=logging.INFO, stream=sys.stdout)\n" + textwrap.dedent(code)
        out = _run(code, devices=2)
        return [float(v) for v in out.strip().splitlines()[-1].split()[1:]], out

    final(3, tmp_path / "resumed", True)
    resumed, log = final(5, tmp_path / "resumed", True)
    straight, _ = final(5, tmp_path / "straight", False)
    assert "Loaded checkpoint from step 3" in log
    assert resumed == pytest.approx(straight, rel=1e-6, abs=1e-6)
