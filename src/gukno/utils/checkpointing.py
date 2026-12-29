from flax import nnx, traverse_util
from typing import Optional
from orbax.checkpoint import v1 as ocp
import grain
import jax
import petname
from zoneinfo import ZoneInfo
from datetime import datetime
import json
import os
import warnings
import logging
from typing import Callable, Any, cast

from gukno.matrices.lu import DerivedCache


logger = logging.getLogger(__name__)


def _refresh_derived_caches(node: nnx.Module) -> None:
    """Rebuild non-checkpointed state derived from restored model values."""
    for _, graph_node in nnx.iter_graph(node):
        refresh_cache = getattr(graph_node, "refresh_cache", None)
        if callable(refresh_cache):
            refresh_cache()


class _FrozenGrainIteratorState:
    """Iterator-like wrapper containing an immutable call-time snapshot."""

    def __init__(self, iterator: Any):
        state = iterator.get_state()
        if isinstance(state, (bytes, bytearray, memoryview)):
            self._state = bytes(state)
        else:
            # Grain's DatasetIterator handler serializes dictionary state as
            # JSON. Store the same representation as bytes so its generic
            # DataLoaderIterator branch writes this frozen snapshot verbatim.
            self._state = json.dumps(state, indent=4).encode()

    def get_state(self) -> bytes:
        return self._state


class GrainIteratorCheckpointable:
    """Orbax v1 StatefulCheckpointable adapter for Grain iterators."""

    def __init__(self, iterator: Any):
        self._iterator = iterator
        # Orbax writes in the background while training continues. Snapshot
        # the cursor here, rather than reading a subsequently advanced iterator
        # from the background thread.
        self._save_snapshot = _FrozenGrainIteratorState(iterator)
        self._handler = grain.checkpoint.CheckpointHandler()

    async def save(self, directory):
        # Orbax creates the temporary directory only after this foreground
        # method returns its background awaitable. Awaiting creation here
        # therefore deadlocks the save coordinator.
        async def _background_save():
            created_directory = await directory.await_creation()
            self._handler.save(created_directory, item=self._save_snapshot)

        return _background_save()

    async def load(self, directory, abstract_checkpointable=None):
        del abstract_checkpointable

        async def _background_load():
            self._handler.restore(directory, item=self._iterator)

        return _background_load()


def _from_template(template: Any) -> Any:
    """Use an initial value, but only where there is no state to lose."""
    if jax.tree.leaves(template):
        raise ValueError(
            "The saved optimizer state lacks arrays that the optimizer needs."
        )
    return template


def _is_empty_array(x: Any) -> bool:
    return hasattr(x, "shape") and hasattr(x, "dtype") and getattr(x, "size", 1) == 0


def _drop_empty_arrays(tree: Any) -> Any:
    """Replace zero-size arrays by None: Orbax refuses to save them.

    They hold no values (e.g. the strictly-lower part of a 1x1 Cholesky
    factor), so ``restore_empty_arrays`` rebuilds them exactly from a fresh
    instance.
    """
    if isinstance(tree, dict):
        return {k: _drop_empty_arrays(v) for k, v in tree.items()}
    return None if _is_empty_array(tree) else tree


def restore_empty_arrays(restored: Any, template: Any) -> Any:
    """Put the zero-size arrays of ``template`` back where ``restored`` has None."""
    if isinstance(template, dict) and isinstance(restored, dict):
        out = dict(restored)
        for key, value in template.items():
            for candidate in (key, str(key)):
                if candidate in restored:
                    out[candidate] = restore_empty_arrays(restored[candidate], value)
                    break
            else:
                if _contains_only_empty_arrays(value):
                    out[key] = value
        return out
    if restored is None and _is_empty_array(template):
        return template
    return restored


def _contains_only_empty_arrays(tree: Any) -> bool:
    leaves = jax.tree.leaves(tree)
    return bool(leaves) and all(_is_empty_array(x) for x in leaves)


def _fill_none_from_template(restored: Any, template: Any) -> Any:
    """Restore masked optimizer placeholders from a template pytree.

    Optax marks the parameters outside a partition (as for Muon and the Stiefel
    optimizer) with empty ``MaskedNode`` objects, which checkpoint backends
    return as None. Anything holding arrays must come from the checkpoint.
    """
    if restored is None:
        return _from_template(template)

    if isinstance(restored, dict) and isinstance(template, dict):
        out: dict[Any, Any] = {}
        used_restored_keys: set[Any] = set()

        for key, template_value in template.items():
            restored_key = None

            if key in restored:
                restored_key = key
            elif isinstance(key, int) and str(key) in restored:
                restored_key = str(key)
            elif isinstance(key, str) and key.isdigit() and int(key) in restored:
                restored_key = int(key)

            if restored_key is None:
                out[key] = _from_template(template_value)
                continue

            used_restored_keys.add(restored_key)
            out[key] = _fill_none_from_template(restored[restored_key], template_value)

        for key, value in restored.items():
            if key not in used_restored_keys:
                out[key] = value

        return out

    if isinstance(restored, list) and isinstance(template, list):
        return [
            _fill_none_from_template(r, t)
            for r, t in zip(restored, template, strict=True)
        ]

    if isinstance(restored, tuple) and isinstance(template, tuple):
        return tuple(
            _fill_none_from_template(r, t)
            for r, t in zip(restored, template, strict=True)
        )

    return restored


def replace_checked(
    state: Any,
    pure_dict: dict[str, Any],
    *,
    name: str,
    require_all: bool = True,
) -> None:
    """``nnx.replace_by_pure_dict`` that rejects missing keys and wrong shapes.

    Flax accepts both silently, which would leave parts of a model at their fresh
    initialization or install arrays of the wrong size. Derived caches are
    rebuilt after loading, so they are never required.
    """

    def flatten(tree):
        return {
            tuple(map(str, path)): value
            for path, value in traverse_util.flatten_dict(tree).items()
        }

    saved = flatten(pure_dict)
    current = flatten(nnx.to_pure_dict(state))
    if require_all:
        derived = flatten(nnx.to_pure_dict(state.filter(DerivedCache)))
        missing = sorted(set(current) - set(derived) - set(saved))
        if missing:
            raise ValueError(
                f"Saved {name} state lacks {len(missing)} entries, for example "
                f"{'/'.join(missing[0])}."
            )
    for path, value in saved.items():
        expected = getattr(current.get(path), "shape", None)
        actual = getattr(value, "shape", None)
        if expected is not None and actual is not None and expected != actual:
            raise ValueError(
                f"Saved {name} entry {'/'.join(path)} has shape {actual}, "
                f"expected {expected}."
            )
    nnx.replace_by_pure_dict(state, pure_dict)


def init_run_name():
    """Initialize a unique run name for the experiment, based on the current time and a random pet name."""
    timestamp = datetime.now(ZoneInfo("Europe/Oslo")).strftime("%d.%m-%H.%M")
    run_name = f"{petname.Generate(2, separator='-')}-{timestamp}"
    return run_name


def init_checkpoint_manager(
    relative_path: Optional[str] = None,
    absolute_path: Optional[str] = None,
    run_name: Optional[str] = None,
    save_interval_steps: int = 10_000,
) -> tuple[ocp.training.Checkpointer, bool, str]:

    if save_interval_steps <= 0:
        raise ValueError("save_interval_steps must be positive.")

    if absolute_path is None:
        relative_path = relative_path or "checkpoints"
        absolute_path = os.path.abspath(relative_path)
    # Ensure the base path exists
    os.makedirs(absolute_path, exist_ok=True)

    run_name = run_name or init_run_name()

    # Create full path
    checkpoint_dir = os.path.join(absolute_path, run_name)

    # Ensure the directory is created
    os.makedirs(checkpoint_dir, exist_ok=True)

    logger.info("Using checkpoint path: %s", checkpoint_dir)

    # Initialize the CheckpointManager
    checkpoint_manager = ocp.training.Checkpointer(
        directory=checkpoint_dir,
        save_decision_policy=ocp.training.save_decision_policies.FixedIntervalPolicy(
            save_interval_steps
        ),  # ty:ignore[invalid-argument-type]
        # Checkpoints only serve resumption; the best model is stored in each.
        preservation_policy=ocp.training.preservation_policies.LatestN(
            2
        ),  # ty:ignore[invalid-argument-type]
    )

    latest_checkpoint = checkpoint_manager.latest
    found_existing_checkpoint = latest_checkpoint is not None
    if latest_checkpoint is not None:
        logger.info("Found existing checkpoint at step %s", latest_checkpoint.step)

    return checkpoint_manager, found_existing_checkpoint, run_name


def save_checkpoint(
    checkpoint_manager: ocp.training.Checkpointer,
    model: nnx.Module,
    optimizer: nnx.Optimizer,
    step: int,
    dataloader_iter: Any = None,
    metrics=None,
    ema: nnx.EMA | None = None,
    train_rng: nnx.Rngs | None = None,
    training_state: dict[str, Any] | None = None,
    *,
    force: bool = False,
    overwrite: bool = False,
):
    state = {
        # Derived caches are recreated from authoritative model state after a
        # restore.  Persisting them would duplicate fixed matrices and make
        # older checkpoints incompatible whenever a cache is introduced.
        "model": nnx.to_pure_dict(nnx.state(model, nnx.Not(DerivedCache))),
        "optimizer": nnx.to_pure_dict(nnx.state(optimizer)),
    }
    if ema is not None:
        state["ema"] = nnx.to_pure_dict(nnx.state(ema))
    if train_rng is not None:
        state["train_rng"] = nnx.to_pure_dict(nnx.state(train_rng))
    state = {key: _drop_empty_arrays(value) for key, value in state.items()}
    if training_state is not None:
        # It can hold the best model's parameters.
        state["training_state"] = _drop_empty_arrays(training_state)
    checkpointables: dict[str, Any] = {"state": state}

    def _save(items: dict[str, Any]):
        return checkpoint_manager.save_checkpointables_async(
            step,
            items,
            metrics=metrics,
            force=force,
            overwrite=overwrite,
        )

    if dataloader_iter is None:
        return _save(checkpointables)

    # Dataloader state is part of the checkpoint contract. Do not silently
    # produce a state-only checkpoint if Grain serialization fails: such a
    # checkpoint would appear resumable while replaying data from the start.
    checkpointables["train_dataloader"] = GrainIteratorCheckpointable(dataloader_iter)
    return _save(checkpointables)


def load_checkpoint(
    checkpointer: ocp.training.Checkpointer,
    create_model: Callable,
    create_optimizer: Callable,
    step: Optional[int] = None,
    metric: Optional[str] = "val/total_loss",
    dataloader_iter: Any = None,
    create_ema: Callable | None = None,
    train_rng: nnx.Rngs | None = None,
    training_state: dict[str, Any] | None = None,
):
    """Restore model, optimizer, EMA, training RNG, and Grain iterator state.

    ``metric`` remains in the public signature for compatibility; checkpoints
    are restored by the explicit ``step`` or, by default, the latest step.
    """
    del metric

    if step is None:
        latest = checkpointer.latest
        if latest is None:
            raise ValueError("No checkpoints are available to load.")
        step = latest.step

    # Build concrete instances, then overwrite with checkpoint values.
    # Using concrete optimizer state is important for masked optimizers
    # (e.g. Muon), where abstract construction can lose leaf structure.
    model = create_model()
    optimizer = create_optimizer(model)
    ema = create_ema(model) if create_ema is not None else None

    graphdef_model, state_model = nnx.split(model)
    graphdef_optimizer, state_optimizer = nnx.split(optimizer)
    if ema is not None:
        graphdef_ema, state_ema = nnx.split(ema)

    # Restore checkpointables when available; fall back to legacy pytree checkpoints.
    restored_state: dict[str, Any]
    try:
        # Do not supply the concrete optimizer as an abstract restore target.
        # Optax partition masks contain MaskedNode sentinels, which Orbax can
        # otherwise materialize as ordinary tuples and corrupt the state tree.
        # The checkpoint's sharding metadata is safe for the same-topology
        # training resumes supported here; `_fill_none_from_template` below
        # reconstructs masked leaves against the freshly initialized optimizer.
        abstract_checkpointables = {"state": None}
        if dataloader_iter is not None:
            abstract_checkpointables["train_dataloader"] = GrainIteratorCheckpointable(
                dataloader_iter
            )
        restored_checkpointables = checkpointer.load_checkpointables(
            step, abstract_checkpointables
        )
        restored_state = cast(dict[str, Any], restored_checkpointables["state"])
    except Exception as exc:
        if dataloader_iter is not None:
            raise RuntimeError(
                "Failed to restore the complete checkpoint, including the "
                "training dataloader state. Refusing a state-only resume "
                "because it would replay training samples."
            ) from exc
        warnings.warn(
            "Failed to load checkpointables; retrying a legacy pytree load. "
            f"Original error: {exc}",
            RuntimeWarning,
        )
        restored_state = cast(dict[str, Any], checkpointer.load_pytree(step))

    replace_checked(
        state_model,
        restore_empty_arrays(restored_state["model"], nnx.to_pure_dict(state_model)),
        name="model",
    )
    optimizer_template = nnx.to_pure_dict(state_optimizer)
    optimizer_restored = _fill_none_from_template(
        restore_empty_arrays(restored_state["optimizer"], optimizer_template),
        optimizer_template,
    )
    # Masked optimizer leaves are legitimately absent and come from the template.
    replace_checked(
        state_optimizer, optimizer_restored, name="optimizer", require_all=False
    )
    if ema is not None:
        ema_restored = restored_state.get("ema")
        legacy_ema = ema_restored is None
        if legacy_ema:
            # Before nnx.EMA was adopted, checkpoints stored a complete target
            # model. Wrap those parameters in the state shape expected by EMA;
            # checkpoints without a target initialize it from the online model.
            ema_params = restored_state.get("ema_model", restored_state["model"])
            ema_restored = {"params": ema_params}
        ema_restored = restore_empty_arrays(ema_restored, nnx.to_pure_dict(state_ema))
        replace_checked(
            state_ema, ema_restored, name="EMA", require_all=not legacy_ema
        )
    if train_rng is not None and "train_rng" in restored_state:
        train_rng_state = nnx.state(train_rng)
        nnx.replace_by_pure_dict(train_rng_state, restored_state["train_rng"])
        nnx.update(train_rng, train_rng_state)
    if training_state is not None:
        training_state.clear()
        training_state.update(restored_state.get("training_state", {}))

    model = nnx.merge(graphdef_model, state_model)
    _refresh_derived_caches(model)
    optimizer = nnx.merge(graphdef_optimizer, state_optimizer)
    if ema is not None:
        ema = nnx.merge(graphdef_ema, state_ema)
        return model, optimizer, ema, step, dataloader_iter

    return model, optimizer, step, dataloader_iter
