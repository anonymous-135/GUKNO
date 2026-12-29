from __future__ import annotations

from flax import nnx

from baselines.eno import ENO
from baselines.fno_stepper import FNOStepper
from baselines.unet_stepper import UNetStepper
from baselines.hnko import HNKO
from baselines.kno import KNO
from examples.utils.problem_specs import ProblemSpec
from gukno.networks.gukno import GUKNO
from gukno.utils.activation_fns import get_activation_fn
from gukno.utils.kernel_inits import get_kernel_init


def _kwargs(config):
    kwargs = dict(config.items()) if hasattr(config, "items") else dict(config)
    activation = kwargs.get("activation")
    if isinstance(activation, str):
        kwargs["activation"] = get_activation_fn(activation)
    return kwargs


def _shared_mlp_args(arch_config, specific_args):
    return {
        "hidden_dim": arch_config.hidden_dim,
        "num_layers": arch_config.num_layers,
        **_kwargs(specific_args),
    }


def _fno_args(arch_config):
    args = {
        "shared_params": arch_config.shared_params,
        "original_fno_backbone": arch_config.original_fno_backbone,
        "num_layers": arch_config.num_layers,
        "dropout": arch_config.fno_channel_dropout,
        "hidden_dim": arch_config.hidden_dim,
        "modes": arch_config.modes,
        "norm" : arch_config.norm,
        "pre_activation": arch_config.pre_activation,
        "spectral_conv_type": getattr(
            arch_config,
            "spectral_conv_type",
            "standard",
        ),
    }
    return args


def create_fno_stepper(problem_spec: ProblemSpec, arch_config, *, rngs: nnx.Rngs):
    kernel_init = get_kernel_init(arch_config.kernel_init)
    dt = problem_spec.train_dt if getattr(arch_config, "dt", None) is None else arch_config.dt
    return FNOStepper(
        temporal_resolution=problem_spec.train_temporal_resolution,
        spatial_dims=problem_spec.spatial_dims,
        channels=problem_spec.train_channels,
        complex_valued=problem_spec.train_complex_valued,
        complex_weights=getattr(arch_config, "complex_weights", False),
        convert_complex_to_real=getattr(arch_config, "convert_complex_to_real", False),
        periodic_bcs=getattr(arch_config, "periodic_bcs", problem_spec.train_periodic_bcs),
        positional_encoding=arch_config.positional_encoding,
        kernel_init=kernel_init,
        dt=dt,
        fno_args=_fno_args(arch_config),
        rngs=rngs,
    )


def create_kno(problem_spec: ProblemSpec, arch_config, *, rngs: nnx.Rngs):
    dt = problem_spec.train_dt if getattr(arch_config, "dt", None) is None else arch_config.dt
    return KNO(
        spatial_dims=problem_spec.spatial_dims,
        channels=problem_spec.train_channels,
        complex_valued=problem_spec.train_complex_valued,
        operator_size=arch_config.operator_size,
        modes=arch_config.modes,
        decompose=arch_config.decompose,
        linear_type=getattr(arch_config, "linear_type", True),
        dt=dt,
        rngs=rngs,
    )


def create_unet_stepper(problem_spec: ProblemSpec, arch_config, *, rngs: nnx.Rngs):
    dt = problem_spec.train_dt if getattr(arch_config, "dt", None) is None else arch_config.dt
    multipliers = arch_config.channel_multipliers
    if isinstance(multipliers, str):
        multipliers = [int(m) for m in multipliers.split(",") if m.strip()]
    return UNetStepper(
        temporal_resolution=problem_spec.train_temporal_resolution,
        spatial_dims=problem_spec.spatial_dims,
        channels=problem_spec.train_channels,
        complex_valued=problem_spec.train_complex_valued,
        hidden_dim=arch_config.hidden_dim,
        channel_multipliers=tuple(multipliers),
        blocks_per_level=arch_config.blocks_per_level,
        norm_groups=arch_config.norm_groups,
        residual=arch_config.residual,
        dt=dt,
        rngs=rngs,
    )


def create_hnko(problem_spec: ProblemSpec, arch_config, *, rngs: nnx.Rngs):
    kernel_init = get_kernel_init(arch_config.kernel_init)
    dt = problem_spec.train_dt if getattr(arch_config, "dt", None) is None else arch_config.dt
    return HNKO(
        koopman_dim=arch_config.koopman_dim,
        spatial_discretization=problem_spec.train_spatial_discretization,
        channels=problem_spec.train_channels,
        r=arch_config.r,
        q=arch_config.q,
        stiefel_method=arch_config.stiefel_method,
        encoder_args=_shared_mlp_args(arch_config, arch_config.encoder_args),
        decoder_args=_shared_mlp_args(arch_config, arch_config.decoder_args),
        complex_valued=problem_spec.train_complex_valued,
        convert_complex_to_real=getattr(arch_config, "convert_complex_to_real", None),
        kernel_init=kernel_init,
        dt=dt,
        koopman_steps=getattr(arch_config, "koopman_steps", None),
        periodic=problem_spec.train_periodic_bcs,
        rngs=rngs,
    )


def create_gukno(problem_spec: ProblemSpec, arch_config, *, rngs: nnx.Rngs):
    kernel_init = get_kernel_init(arch_config.kernel_init)
    dt = problem_spec.train_dt if getattr(arch_config, "dt", None) is None else arch_config.dt
    dt_koop = getattr(arch_config, "dt_koop", None)
    dt_koop = float("inf") if dt_koop is None else dt_koop
    autoencoder_type = getattr(arch_config, "autoencoder_type", "glow")
    fno_args = _fno_args(arch_config)
    kwargs = {
        "spatial_dims": problem_spec.spatial_dims,
        "channels": problem_spec.train_channels,
        "dt": dt,
        "dt_koop": dt_koop,
        "dropout": arch_config.koopman_dropout,
        "rank": arch_config.koopman_rank,
        "koopman_matrix": arch_config.koopman_matrix,
        "stiefel_method": arch_config.stiefel_method,
        "gram_matrix": arch_config.gram_matrix,
        "kernel_init": kernel_init,
        "encoder_args": fno_args,
        "decoder_args": fno_args,
        "eigval_network": getattr(arch_config, "eigval_network", True),
        "eigval_refresh_mode": getattr(
            arch_config,
            "eigval_refresh_mode",
            "trajectory",
        ),
        "eigval_context_mode": getattr(
            arch_config,
            "eigval_context_mode",
            "invariants",
        ),
        "eigval_network_type": getattr(arch_config, "eigval_network_type", "mlp"),
        "eigval_num_layers": getattr(arch_config, "eigval_num_layers", 2),
        "eigval_w0": getattr(arch_config, "eigval_w0", 30.0),
        "eigval_w0_initial": getattr(arch_config, "eigval_w0_initial", 30.0),
        "gram_identity_init": getattr(arch_config, "gram_identity_init", True),
        "gram_trainable": getattr(arch_config, "gram_trainable", True),
        "gram_dense_parameterization": getattr(arch_config, "gram_dense_parameterization", True),
        "gram_determinant_normalize": getattr(
            arch_config,
            "gram_determinant_normalize",
            False,
        ),
        "gram_spectral_normalize": getattr(
            arch_config,
            "gram_spectral_normalize",
            False,
        ),
        "gram_spectral_condition_max": getattr(
            arch_config,
            "gram_spectral_condition_max",
            0.0,
        ),
        "stiefel_dense_parameterization": getattr(arch_config, "stiefel_dense_parameterization", True),
        "rollout_type": getattr(arch_config, "rollout_type", "physical"),
        "autoencoder_type": autoencoder_type,
        "norm": getattr(arch_config, "norm", None),
        "rngs": rngs,
    }
    if hasattr(arch_config, "convert_complex_to_real"):
        kwargs["convert_complex_to_real"] = arch_config.convert_complex_to_real
    if problem_spec.train_complex_valued:
        kwargs["complex_valued"] = True
    if autoencoder_type == "glow":
        autoencoder_args = _kwargs(getattr(arch_config, "autoencoder_args", {}))
        autoencoder_args.setdefault("resolution", problem_spec.train_spatial_discretization)
        kwargs["autoencoder_args"] = autoencoder_args
    return GUKNO(arch_config.koopman_dim, **kwargs)


def create_eno(problem_spec: ProblemSpec, arch_config, *, rngs: nnx.Rngs):
    if not problem_spec.eno_supported:
        raise ValueError(f"ENO is not configured for problem '{problem_spec.name}'.")
    kernel_init = get_kernel_init(arch_config.kernel_init)
    # The time window the operator net learns; inference restarts from the last
    # prediction every window. 0 is the whole training trajectory.
    window_steps = int(getattr(arch_config, "time_window_steps", 0) or 0)
    if not 0 <= window_steps < problem_spec.train_temporal_resolution:
        raise ValueError(
            "arch.time_window_steps must lie in "
            f"[0, {problem_spec.train_temporal_resolution - 1}], got {window_steps}."
        )
    if window_steps:
        t_max = window_steps * problem_spec.train_dt
        temporal_discretization = window_steps + 1
    else:
        t_max = problem_spec.t_end_train
        temporal_discretization = problem_spec.train_temporal_resolution
    return ENO(
        spatial_discretization=problem_spec.train_spatial_discretization,
        temporal_discretization=temporal_discretization,
        hidden_dim=arch_config.hidden_dim,
        num_layers=arch_config.num_layers,
        spatial_dims=problem_spec.spatial_dims,
        channels=problem_spec.eno_channels or problem_spec.train_channels,
        activation=get_activation_fn(arch_config.activation),
        kernel_init=kernel_init,
        x_domain=[[0.0, length] for length in problem_spec.domain],
        t_domain=[0.0, t_max],
        dt=problem_spec.train_dt,
        periodic=problem_spec.train_periodic_bcs,
        G=arch_config.G or problem_spec.eno_operator,
        t_max=t_max,
        rngs=rngs,
    )


MODEL_FACTORIES = {
    "eno": create_eno,
    "fno_stepper": create_fno_stepper,
    "unet_stepper": create_unet_stepper,
    "hnko": create_hnko,
    "kno": create_kno,
    "gukno": create_gukno,
}


def get_model_factory(model: str):
    try:
        return MODEL_FACTORIES[model]
    except KeyError as exc:
        supported = ", ".join(sorted(MODEL_FACTORIES))
        raise ValueError(f"Unknown model '{model}'. Supported models: {supported}") from exc
