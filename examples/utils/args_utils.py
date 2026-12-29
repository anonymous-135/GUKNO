import argparse
import importlib
import ml_collections

from gukno.loss_fns.reconstruction import uses_reconstruction
from gukno.utils.rollout_schedules import (
    parse_rollout_compositions,
    parse_rollout_composition_weights,
    rollout_schedule_label,
)

_STIEFEL_ARCH_METHODS = {"exp", "cayley", "muon", "pogo"}

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def load_selected_config(argv, default_config_name: str):
    """Load config from the root configs package using --config if provided."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=str, default=default_config_name)
    args, _ = parser.parse_known_args(argv)

    config_name = args.config or default_config_name
    if config_name.endswith(".py"):
        config_name = config_name[:-3]

    if config_name.startswith("config_"):
        config_name = config_name[len("config_"):]

    module_name = f"configs.{config_name}"
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise ValueError(
            f"Could not find config module '{module_name}'. "
            "Place the file in the root configs directory."
        ) from exc

    if not hasattr(module, "get_config"):
        raise ValueError(f"Config module '{module_name}' does not define get_config().")

    return module.get_config()


def add_config_args(parser: argparse.ArgumentParser, config: ml_collections.ConfigDict, prefix=""):
    """
    Recursively adds arguments to the argparse parser based on the ConfigDict.

    Args:
        parser: The argparse parser to add arguments to.
        config: The ConfigDict to traverse.
        prefix: The prefix for the argument names (used for recursion).
    """
    if prefix == "" and "--count_params" not in parser._option_string_actions:
        parser.add_argument(
            "--count_params",
            action="store_true",
            help="Print the number of model parameters and exit without training.",
        )

    for key, value in config.items():
        # Construct the argument name with the current prefix
        arg_name = f"{prefix}{key}" if prefix else key

        if isinstance(value, ml_collections.ConfigDict):
            # Recurse for nested ConfigDicts
            add_config_args(parser, value, prefix=f"{arg_name}.")
        else:
            # Determine the type of the value
            # Note: ml_collections preserves types, so we can use type(value)
            # For None, we default to str, or we could skip it/warn.
            # However, usually config defaults are typed.

            arg_type = type(value)

            # Handle boolean specifically to allow cleaner CLI usage
            if isinstance(value, bool):
                arg_type = str2bool
            elif value is None:
                # If None, we can't infer type easily. We'll default to str
                # but this might be risky if we expect an int later.
                # ml_collections allows dynamic typing so str might be safest override path.
                arg_type = str

            # Check if argument already exists to avoid duplicates/conflicts
            # We use a simple check against internal _option_string_actions
            if f"--{arg_name}" not in parser._option_string_actions:
                 parser.add_argument(
                    f"--{arg_name}",
                    type=arg_type,
                    default=value, # We set default to the config value
                    help=f"Override for config.{arg_name} (default: {value})"
                )


def _get_leaf_and_parent(
    config: ml_collections.ConfigDict,
    dotted_key: str,
) -> tuple[bool, ml_collections.ConfigDict | None, str | None]:
    """Resolve a dotted config path and return (is_valid, parent_dict, leaf_key)."""
    keys = dotted_key.split(".")
    current_level = config

    for key in keys[:-1]:
        if key in current_level and isinstance(current_level[key], ml_collections.ConfigDict):
            current_level = current_level[key]
        else:
            return False, None, None

    leaf_key = keys[-1]
    if leaf_key not in current_level:
        return False, None, None

    return True, current_level, leaf_key


def _normalize_stiefel_config(
    config: ml_collections.ConfigDict,
    overridden_keys: set[str],
    original_values: dict[str, object],
):
    """Validate Stiefel architecture method after CLI overrides."""
    del overridden_keys, original_values

    if "arch" not in config or "stiefel_method" not in config.arch:
        return
    arch_method = config.arch.stiefel_method

    if arch_method not in _STIEFEL_ARCH_METHODS:
        raise ValueError(
            "Unsupported architecture Stiefel method "
            f"'{arch_method}'. Expected one of: {sorted(_STIEFEL_ARCH_METHODS)}"
        )


def _normalize_shared_autoencoder_arch(
    config: ml_collections.ConfigDict,
    overridden_keys: set[str],
    original_values: dict[str, object],
):
    """Apply explicit shared arch overrides to both autoencoder halves."""
    del original_values

    if "arch" not in config:
        return

    arch = config.arch
    if "encoder_args" not in arch or "decoder_args" not in arch:
        return

    for key in ("hidden_dim", "num_layers"):
        shared_key = f"arch.{key}"
        if shared_key not in overridden_keys or key not in arch:
            continue

        for args_name in ("encoder_args", "decoder_args"):
            nested_key = f"arch.{args_name}.{key}"
            if nested_key not in overridden_keys and key in arch[args_name]:
                arch[args_name][key] = arch[key]


def _normalize_ema_loss_config(
    config: ml_collections.ConfigDict,
    overridden_keys: set[str],
    original_values: dict[str, object],
):
    """Normalize legacy FAE EMA targets to their stop-gradient behavior."""
    del overridden_keys, original_values

    if "loss_fn" not in config:
        return
    loss_fn = config.loss_fn
    if bool(getattr(loss_fn, "latent_ema_encoder", False)):
        loss_fn.latent_stop_gradient = True


def _normalize_rollout_loss_weights(
    config: ml_collections.ConfigDict,
    overridden_keys: set[str],
    original_values: dict[str, object],
):
    """Materialize per-path weights from objective and rollout fractions."""
    del overridden_keys, original_values

    if "loss_fn" not in config:
        return
    loss_fn = config.loss_fn
    required_fields = {
        "rollout_path_weights",
        "physical_prediction_weight",
        "koopman_prediction_weight",
    }
    if not required_fields <= set(loss_fn):
        return

    sampling_policy = str(
        getattr(loss_fn, "rollout_sampling_policy", "fixed")
    ).lower()
    physical_weight = float(loss_fn.physical_prediction_weight)
    koopman_weight = float(loss_fn.koopman_prediction_weight)
    if physical_weight < 0.0 or koopman_weight < 0.0:
        raise ValueError(
            "Physical and Koopman prediction weights must be non-negative."
        )
    include_fixed_paths = sampling_policy.endswith("_plus_fixed")
    if sampling_policy != "fixed" and not include_fixed_paths:
        loss_fn.weights = ml_collections.ConfigDict(
            {
                "physical_prediction_loss_random_path": physical_weight,
                "koopman_prediction_loss_random_path": koopman_weight,
            }
        )
        return

    total_steps = int(loss_fn.koopman_steps) * int(loss_fn.repeat_steps)
    schedules = parse_rollout_compositions(
        loss_fn.rollout_paths,
        total_steps=total_steps,
    )
    if include_fixed_paths and not schedules:
        raise ValueError(
            f"{sampling_policy} requires one or more fixed rollout paths."
        )
    if not schedules and sampling_policy == "fixed":
        schedules = ((total_steps,),)
        stepwise = (1,) * total_steps
        if stepwise != schedules[0]:
            schedules += (stepwise,)
    path_weights = parse_rollout_composition_weights(
        loss_fn.rollout_path_weights,
        num_schedules=len(schedules) + int(include_fixed_paths),
    )
    materialized = {}
    if include_fixed_paths:
        random_path_weight, *fixed_path_weights = path_weights
        materialized["physical_prediction_loss_random_path"] = (
            physical_weight * random_path_weight
        )
        materialized["koopman_prediction_loss_random_path"] = (
            koopman_weight * random_path_weight
        )
    else:
        fixed_path_weights = path_weights
    for schedule, path_weight in zip(
        schedules,
        fixed_path_weights,
        strict=True,
    ):
        label = rollout_schedule_label(schedule)
        materialized[f"physical_prediction_loss_path_{label}"] = (
            physical_weight * path_weight
        )
        materialized[f"koopman_prediction_loss_path_{label}"] = (
            koopman_weight * path_weight
        )
    if uses_reconstruction(config):
        materialized["autoencoder_loss"] = float(
            getattr(loss_fn, "autoencoder_loss_weight", 1.0)
        )
    loss_fn.weights = ml_collections.ConfigDict(materialized)


def update_config_from_args(config: ml_collections.ConfigDict, args: argparse.Namespace):
    """
    Updates the config object based on the parsed arguments.

    Args:
        config: The ConfigDict to update.
        args: The parsed arguments namespace.
    """
    # We iterate over the args that match config keys and update them
    # Since args is flat and config is nested, we need to handle the dot notation mapping

    args_dict = vars(args)
    overridden_keys: set[str] = set()
    original_values: dict[str, object] = {}

    for key, value in args_dict.items():
        # Skip arguments that were not set (None) or are not related to config
        # Note: argparser defaults are set to the config values in add_config_args,
        # so 'value' here will be the config default OR the override.
        # However, to be safe and support partial updates, we can just update everything
        # that looks like a config path.

        if value is None:
            continue

        valid_path, current_level, leaf_key = _get_leaf_and_parent(config, key)

        if valid_path and current_level is not None and leaf_key is not None:
             # If the value in config is a ConfigDict, we shouldn't overwrite it with a scalar
             # (unless the user intends to replace a whole block, which is rare via CLI flags)
             if not isinstance(current_level[leaf_key], ml_collections.ConfigDict):
                 previous = current_level[leaf_key]
                 original_values[key] = previous
                 if previous != value:
                     overridden_keys.add(key)
                 current_level[leaf_key] = value

    _normalize_stiefel_config(config, overridden_keys, original_values)
    _normalize_shared_autoencoder_arch(config, overridden_keys, original_values)
    _normalize_ema_loss_config(config, overridden_keys, original_values)
    _normalize_rollout_loss_weights(config, overridden_keys, original_values)

    if args_dict.get("count_params", False):
        config.training.count_params = True
