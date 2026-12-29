from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


MIN_STEPS = 40_000
DEFAULT_STEPS = 40_000
CONFIG_NAME = "gukno_pushforward_curriculum"
RECIPE_VERSION = 4
# The final GUKNO recipe (2026-12-08; tuned on KdV and NLS, three seeds):
# gradients through 4 Koopman blocks in every stage, a 1000-update ramp at every
# warm restart, physical loss weight 30, learning rate 3e-3 (autoencoder 9e-4),
# and the six-block zero-pad encoder with cross-band couplings. 100k steps at
# 1e-3 were no better than 40k at 3e-3.
GRADIENT_BLOCKS = 4
RESTART_WARMUP_STEPS = 1000
LEARNING_RATE = "3e-3"
AUTOENCODER_LEARNING_RATE = "9e-4"
PHYSICAL_PREDICTION_WEIGHT = "30.0"
ENCODER_ARGS = (
    "--arch.autoencoder_args.channel_lift", "zero_pad",
    "--arch.autoencoder_args.num_layers", "6",
    "--arch.autoencoder_args.coupling_type", "cross_band_additive",
)
# ZK (decided 2026-12-08): 20k steps, horizons 8 then 16. One ZK step costs
# about 50 times a 1D step (64x64 states), and horizon 32 does not fit a 32 GB
# GPU at the 16-step gradient window. Every model gets this ZK budget.
ZK_STEPS = 20_000
ZK_MAX_HORIZON = 16
# GPUs per run: the batch of 32 is split over them (data parallel).
GPUS_PER_RUN_CHOICES = (1, 2, 4)


def default_budget(problem: str) -> tuple[int, int | None]:
    """(num_steps, max_horizon) of the default curriculum for ``problem``."""
    return (ZK_STEPS, ZK_MAX_HORIZON) if problem == "zk" else (DEFAULT_STEPS, None)


def physical_batch(problem: str, gpus_per_run: int) -> tuple[int, int, bool]:
    """(batch per update micro-step, gradient accumulation, rollout remat).

    The effective batch is 32 in every case. A ZK sample at horizon 16 needs
    about 3.7 GB of activations, so one 32 GB GPU takes 8 samples (4
    accumulation steps), two GPUs take 16 each with the rollout blocks
    recomputed in the backward pass, and four take 8 each.
    """
    if gpus_per_run not in GPUS_PER_RUN_CHOICES:
        raise ValueError(f"--gpus_per_run must be one of {GPUS_PER_RUN_CHOICES}.")
    if problem != "zk":
        return 32, 1, False
    if gpus_per_run == 1:
        return 8, 4, False
    return 32, 1, gpus_per_run == 2


@dataclass(frozen=True)
class CurriculumStage:
    index: int
    horizon: int
    end_step: int
    gradient_window: int


@dataclass(frozen=True)
class CurriculumRequest:
    problem: str
    seeds: tuple[int, ...]
    gpus: tuple[str, ...]
    num_steps: int = DEFAULT_STEPS
    run_name: str | None = None
    extra_args: tuple[str, ...] = ()
    project_root: Path = Path.cwd()
    # Steps between re-encodings in the training rollouts (the Koopman block).
    rollout_block: int = 4
    # Stop the curriculum at this horizon: its stage becomes the final one and
    # runs to num_steps (ZK at 16: a 40k curriculum of 64x64 states takes 30-40 h).
    max_horizon: int | None = None
    # Gradient window per stage, in Koopman blocks (e.g. (1, 2, 3, 4)); None is
    # the final recipe (GRADIENT_BLOCKS in every stage). Windows longer than a
    # stage's rollout mean full backpropagation.
    gradient_blocks: tuple[int, ...] | None = None
    # GPUs per run: each seed's batch is split over this many GPUs, and the
    # GPU list is used in groups of this size (one seed per group).
    gpus_per_run: int = 1


def curriculum_stages(
    problem: str, num_steps: int, max_horizon: int | None = None
) -> tuple[CurriculumStage, ...]:
    if problem not in {"kdv", "nls", "zk"}:
        raise ValueError(
            "The default curriculum is available only for KdV, NLS, and ZK."
        )
    final_horizon = 32 if problem == "zk" else 64
    stages = (
        CurriculumStage(0, 8, 10_000, 4),
        CurriculumStage(1, 16, 20_000, 4),
        CurriculumStage(2, 32, 30_000, 4),
        CurriculumStage(3, final_horizon, num_steps, 8),
    )
    if max_horizon is None or max_horizon >= final_horizon:
        if num_steps < MIN_STEPS:
            raise ValueError(
                f"The default curriculum requires --num_steps >= {MIN_STEPS}."
            )
        return stages
    kept = tuple(stage for stage in stages if stage.horizon <= max_horizon)
    if not kept or kept[-1].horizon != max_horizon:
        raise ValueError(
            f"--max_horizon must be one of {sorted({s.horizon for s in stages})}."
        )
    *head, last = kept
    start = head[-1].end_step if head else 0
    if num_steps <= start:
        raise ValueError(
            f"--max_horizon {max_horizon} requires --num_steps > {start}."
        )
    return (*head, CurriculumStage(last.index, last.horizon, num_steps, last.gradient_window))


def _backprop_steps(request: CurriculumRequest, stage: CurriculumStage) -> int:
    block = request.rollout_block
    if request.gradient_blocks is not None:
        if len(request.gradient_blocks) != 4 or min(request.gradient_blocks) <= 0:
            raise ValueError("--gradient_blocks needs four positive block counts, one per stage.")
        return request.gradient_blocks[stage.index] * block
    return GRADIENT_BLOCKS * block if block == 4 else max(stage.gradient_window, block)


def _stages(request: CurriculumRequest) -> tuple[CurriculumStage, ...]:
    return curriculum_stages(request.problem, request.num_steps, request.max_horizon)


def _repeat_block(block: int, total: int) -> str:
    if total % block:
        raise ValueError(f"Horizon {total} is not divisible by rollout block {block}.")
    return ",".join([str(block)] * (total // block))


def _patience_start(num_steps: int, final_stage_start: int = 30_000) -> int:
    return final_stage_start + int(0.8 * (num_steps - final_stage_start))


def _metric_for_horizon(horizon: int, block: int = 4) -> str:
    label = "x".join([str(block)] * (horizon // block))
    return f"val/physical_prediction_loss_path_{label}"


def _stable_wandb_id(problem: str, invocation_id: str, seed: int) -> str:
    digest = hashlib.sha1(
        f"{problem}:{invocation_id}:{seed}".encode()
    ).hexdigest()[:12]
    return f"dc-{problem}-s{seed}-{digest}"


def stage_args(
    request: CurriculumRequest,
    invocation_id: str,
    stage: CurriculumStage,
    seed: int,
) -> list[str]:
    # Synchronized final-stage stress tests include the widest gradient
    # window, periodic Stiefel projection, and completed device work. KdV and
    # NLS support the intended effective batch directly; ZK requires a smaller
    # physical batch on 32 GiB GPUs.
    batch, grad_accum, remat = physical_batch(request.problem, request.gpus_per_run)
    # Validation is not split over GPUs; ZK keeps its single-GPU size.
    validation_batch = 8 if request.problem == "zk" else batch
    parallel_args = (
        ("--training.data_parallel_devices", str(request.gpus_per_run))
        if request.gpus_per_run > 1 else ()
    )
    remat_args = ("--loss_fn.remat_rollout_blocks", "true") if remat else ()
    run_stem = request.run_name or invocation_id
    run_name = f"{run_stem}_s{seed}"
    stages = _stages(request)
    final_stage = stage.index == stages[-1].index
    final_start = stages[-2].end_step if len(stages) > 1 else 0
    block = request.rollout_block
    metric = _metric_for_horizon(stage.horizon, block)
    restart_steps = ",".join(str(s.end_step) for s in stages)
    return [
        "--problem", request.problem,
        "--model", "gukno",
        "--config", CONFIG_NAME,
        "--num_steps", str(stage.end_step),
        "--run_name", run_name,
        "--seed", str(seed),
        "--wandb.group", run_stem,
        "--wandb.run_id", _stable_wandb_id(request.problem, invocation_id, seed),
        "--wandb.resume_mode", "allow",
        "--pushforward_curriculum_variant", "default_r4_horizon_curriculum",
        "--curriculum_horizon", str(stage.horizon),
        "--curriculum_stage", str(stage.index),
        "--loss_fn.koopman_steps", str(block),
        "--loss_fn.repeat_steps", str(stage.horizon // block),
        # The final recipe (block 4): gradients through GRADIENT_BLOCKS blocks
        # in every stage. Other blocks (an ablation) keep the stage windows.
        "--loss_fn.backprop_steps", str(_backprop_steps(request, stage)),
        "--loss_fn.rollout_paths", _repeat_block(block, stage.horizon),
        "--loss_fn.rollout_sampling_policy", "fixed",
        "--loss_fn.rollout_path_weights", "1",
        "--loss_fn.physical_prediction_weight", PHYSICAL_PREDICTION_WEIGHT,
        "--loss_fn.koopman_prediction_weight", "100.0",
        "--loss_fn.truncate_rollout_boundaries", "false",
        # G is calibrated from the corpus (config.gram_calibration), not trained.
        "--loss_fn.gram_regularizer", "none",
        "--loss_fn.gram_regularizer_weight", "0.0",
        "--arch.eigval_refresh_mode", "trajectory",
        "--arch.eigval_context_mode", "invariants",
        "--training.best_model_metric", metric,
        "--training.early_stopping_enabled", str(final_stage).lower(),
        "--training.early_stopping_metric", metric,
        # Patience starts once the final stage's cosine learning rate is below
        # about 10% of its peak (80% of the stage). Starting it at the stage's
        # beginning stopped 100k runs 10k steps in, at a high learning rate,
        # before they improved on the stage-2 model.
        "--training.early_stopping_start_step",
        str(_patience_start(request.num_steps, final_start)),
        "--training.early_stopping_patience_steps", "10000",
        "--training.early_stopping_min_relative_delta", "0.001",
        "--training.validate_at_start", str(final_stage).lower(),
        "--optim.lr_schedule", "cosine_warm_restarts",
        "--optim.cosine_restart_steps", restart_steps,
        "--optim.cosine_alpha", "0.001",
        "--optim.cosine_restart_warmup_steps", str(RESTART_WARMUP_STEPS),
        "--optim.learning_rate", LEARNING_RATE,
        "--optim.autoencoder_learning_rate", AUTOENCODER_LEARNING_RATE,
        *ENCODER_ARGS,
        "--dataloader.batch_size", str(batch),
        "--dataloader.validation_batch_size", str(validation_batch),
        "--dataloader.validation_seed", "0",
        "--dataloader.validation_drop_remainder", "false",
        "--dataloader.apply_problem_batch_size_cap", "false",
        "--optim.grad_accum_steps", str(grad_accum),
        *parallel_args,
        *remat_args,
        *request.extra_args,
    ]


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary = Path(file.name)
            json.dump(payload, file, indent=2, sort_keys=True)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _signature(request: CurriculumRequest) -> dict:
    # GPU placement may change when retrying after an OOM and is intentionally
    # excluded from compatibility checks.
    return {
        "recipe_version": RECIPE_VERSION,
        "problem": request.problem,
        "seeds": list(request.seeds),
        "num_steps": request.num_steps,
        "run_name": request.run_name,
        "extra_args": list(request.extra_args),
        # Only when changed, so existing invocations keep their signature.
        **({"rollout_block": request.rollout_block} if request.rollout_block != 4 else {}),
        **({"max_horizon": request.max_horizon} if request.max_horizon is not None else {}),
        **({"gradient_blocks": list(request.gradient_blocks)} if request.gradient_blocks is not None else {}),
        # The batch layout follows from it, and a checkpoint resumes only
        # with the same batch size and accumulation.
        **({"gpus_per_run": request.gpus_per_run} if request.gpus_per_run != 1 else {}),
    }


def _new_invocation_id() -> str:
    timestamp = datetime.now(ZoneInfo("Europe/Oslo")).strftime("%Y%m%d-%H%M%S")
    entropy = hashlib.sha1(os.urandom(16)).hexdigest()[:4]
    return f"dc-{timestamp}-{entropy}"


def _safe_identity(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-.")
    if not cleaned:
        raise ValueError("--run_name must contain at least one safe character.")
    digest = hashlib.sha1(value.encode()).hexdigest()[:8]
    return f"named-{cleaned[:48]}-{digest}"


def _resolve_invocation(request: CurriculumRequest) -> tuple[str, Path, dict]:
    root = request.project_root / "outputs" / "default_gukno_curriculum"
    signature = _signature(request)
    if request.run_name:
        invocation_id = _safe_identity(request.run_name)
    else:
        latest = _read_json(root / f"{request.problem}-latest.json")
        if (
            latest is not None
            and latest.get("signature") == signature
            and latest.get("status") != "complete"
        ):
            invocation_id = str(latest["invocation_id"])
        else:
            compatible = []
            problem_root = root / request.problem
            if problem_root.exists():
                for candidate in problem_root.iterdir():
                    manifest = _read_json(candidate / "manifest.json")
                    if (
                        manifest is not None
                        and manifest.get("signature") == signature
                        and manifest.get("status") != "complete"
                    ):
                        compatible.append(
                            (candidate.stat().st_mtime_ns, candidate.name)
                        )
            invocation_id = (
                max(compatible)[1] if compatible else _new_invocation_id()
            )
    invocation_dir = root / request.problem / invocation_id
    manifest = _read_json(invocation_dir / "manifest.json") or {
        "invocation_id": invocation_id,
        "signature": signature,
        "status": "pending",
        "stages": [asdict(stage) for stage in _stages(request)],
    }
    if manifest.get("signature") != signature:
        raise ValueError(
            f"Run identity {invocation_id!r} already exists with incompatible settings."
        )
    return invocation_id, invocation_dir, manifest


def _run_seed(
    request: CurriculumRequest,
    invocation_id: str,
    invocation_dir: Path,
    seed: int,
    gpu: str,
) -> None:
    train_script = request.project_root / "examples" / "train.py"
    log_path = invocation_dir / f"seed-{seed}.log"
    for stage in _stages(request):
        marker = invocation_dir / f"seed-{seed}-stage-{stage.index}.complete.json"
        if marker.exists():
            continue
        command = [
            sys.executable,
            str(train_script),
            *stage_args(request, invocation_id, stage, seed),
        ]
        print(
            f"Seed {seed}: stage {stage.index} H={stage.horizon} "
            f"W={stage.gradient_window} to step {stage.end_step} on GPU {gpu}; "
            f"log={log_path}",
            flush=True,
        )
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = gpu
        environment.setdefault("PYTHONUNBUFFERED", "1")
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n$ {' '.join(command)}\n")
            log.flush()
            completed = subprocess.run(
                command,
                cwd=request.project_root,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if completed.returncode:
            raise RuntimeError(
                f"Seed {seed}, stage {stage.index} failed with exit code "
                f"{completed.returncode}; see {log_path}."
            )
        _atomic_json(
            marker,
            {"seed": seed, "gpu": gpu, "stage": asdict(stage), "status": "complete"},
        )
    _atomic_json(
        invocation_dir / f"seed-{seed}.complete.json",
        {"seed": seed, "status": "complete"},
    )


def _run_gpu_queue(
    request: CurriculumRequest,
    invocation_id: str,
    invocation_dir: Path,
    seeds: tuple[int, ...],
    gpu: str,
) -> tuple[list[int], list[str]]:
    completed: list[int] = []
    failures: list[str] = []
    for seed in seeds:
        try:
            _run_seed(request, invocation_id, invocation_dir, seed, gpu)
            completed.append(seed)
        except Exception as exc:
            failures.append(str(exc))
    return completed, failures


def _gpu_groups(request: CurriculumRequest) -> tuple[str, ...]:
    """The GPU list in groups of ``gpus_per_run`` (CUDA_VISIBLE_DEVICES values)."""
    size = request.gpus_per_run
    physical_batch(request.problem, size)  # validates the size
    if len(request.gpus) % size:
        raise ValueError(
            f"{len(request.gpus)} GPUs cannot be split into groups of {size} "
            "(--gpus_per_run)."
        )
    return tuple(
        ",".join(request.gpus[start:start + size])
        for start in range(0, len(request.gpus), size)
    )


def run_default_curriculum(request: CurriculumRequest) -> int:
    if not request.seeds or any(seed < 0 for seed in request.seeds):
        raise ValueError("At least one non-negative seed is required.")
    if len(set(request.seeds)) != len(request.seeds):
        raise ValueError("Seeds must be unique.")
    if not request.gpus:
        raise ValueError("At least one GPU is required.")
    gpu_groups = _gpu_groups(request)
    _stages(request)
    invocation_id, invocation_dir, manifest = _resolve_invocation(request)
    invocation_dir.mkdir(parents=True, exist_ok=True)
    manifest["status"] = "running"
    _atomic_json(invocation_dir / "manifest.json", manifest)
    latest_path = (
        request.project_root
        / "outputs"
        / "default_gukno_curriculum"
        / f"{request.problem}-latest.json"
    )
    _atomic_json(
        latest_path,
        {
            "invocation_id": invocation_id,
            "signature": _signature(request),
            "status": "running",
        },
    )
    print(
        f"Default {request.problem.upper()} GUKNO curriculum {invocation_id}: "
        f"seeds={request.seeds}, GPUs={request.gpus}, target={request.num_steps}."
    )
    failures: list[str] = []
    seed_queues = tuple(
        tuple(request.seeds[group_index::len(gpu_groups)])
        for group_index in range(len(gpu_groups))
    )
    active_gpu_queues = tuple(
        (gpu, seeds)
        for gpu, seeds in zip(gpu_groups, seed_queues, strict=True)
        if seeds
    )
    with ThreadPoolExecutor(max_workers=len(active_gpu_queues)) as executor:
        futures = {
            executor.submit(
                _run_gpu_queue,
                request,
                invocation_id,
                invocation_dir,
                seeds,
                gpu,
            ): gpu
            for gpu, seeds in active_gpu_queues
        }
        for future in as_completed(futures):
            completed, gpu_failures = future.result()
            for seed in completed:
                print(f"Seed {seed} complete.")
            failures.extend(gpu_failures)
            for failure in gpu_failures:
                print(failure, file=sys.stderr)

    status = "failed" if failures else "complete"
    manifest["status"] = status
    manifest["failures"] = failures
    _atomic_json(invocation_dir / "manifest.json", manifest)
    _atomic_json(
        latest_path,
        {
            "invocation_id": invocation_id,
            "signature": _signature(request),
            "status": status,
        },
    )
    return int(bool(failures))
