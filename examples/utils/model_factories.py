from __future__ import annotations

from importlib import import_module

from flax import nnx

from baselines.eno import ENO
from baselines.fno_stepper import FNOStepper
from baselines.hnko import HNKO
from examples.utils.problem_specs import ProblemSpec
from gukno.networks.gukno import GUKNO
from gukno.networks.igukno import iGUKNO
from gukno.utils.activation_fns import get_activation_fn
from gukno.utils.kernel_inits import get_kernel_init


GUKNO_LATENT_STATES = {
    "gukno": "function",
    "gukno_function": "function",
    "gukno_vector": "vector",
    "gukno_combined": "combined",
    "igukno": "function",
}


def _rngs_or_default(rngs: nnx.Rngs | None) -> nnx.Rngs:
    return rngs or nnx.Rngs(params=0, dropout=1)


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
    }
    return args


def create_fno_stepper(problem_spec: ProblemSpec, arch_config, *, rngs: nnx.Rngs | None = None):
    rngs = _rngs_or_default(rngs)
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


def create_hnko(problem_spec: ProblemSpec, arch_config, *, rngs: nnx.Rngs | None = None):
    rngs = _rngs_or_default(rngs)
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


def _create_gukno_variant(
    model: str,
    problem_spec: ProblemSpec,
    arch_config,
    *,
    rngs: nnx.Rngs | None = None,
):
    rngs = _rngs_or_default(rngs)
    kernel_init = get_kernel_init(arch_config.kernel_init)
    dt = problem_spec.train_dt if getattr(arch_config, "dt", None) is None else arch_config.dt
    dt_koop = getattr(arch_config, "dt_koop", None)
    dt_koop = float("inf") if dt_koop is None else dt_koop
    latent_state = getattr(arch_config, "latent_state", GUKNO_LATENT_STATES[model])
    autoencoder_type = getattr(arch_config, "autoencoder_type", "glow" if model == "igukno" else "functional")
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
        "encoder_args": _fno_args(arch_config),
        "decoder_args": _fno_args(arch_config),
        "eigval_network": getattr(arch_config, "eigval_network", True),
        "eigval_network_type": getattr(arch_config, "eigval_network_type", "mlp"),
        "eigval_w0": getattr(arch_config, "eigval_w0", 30.0),
        "eigval_w0_initial": getattr(arch_config, "eigval_w0_initial", 30.0),
        "gram_identity_init": getattr(arch_config, "gram_identity_init", True),
        "gram_dense_parameterization": getattr(arch_config, "gram_dense_parameterization", True),
        "stiefel_dense_parameterization": getattr(arch_config, "stiefel_dense_parameterization", True),
        "rollout_type": getattr(arch_config, "rollout_type", "physical"),
        "latent_state": latent_state,
        "autoencoder_type": autoencoder_type,
        "norm": getattr(arch_config, "norm", None),
        "rngs": rngs,
    }
    if hasattr(arch_config, "convert_complex_to_real"):
        kwargs["convert_complex_to_real"] = arch_config.convert_complex_to_real
    if problem_spec.train_complex_valued:
        kwargs["complex_valued"] = True
    if hasattr(arch_config, "autoencoder_args"):
        autoencoder_args = _kwargs(arch_config.autoencoder_args)
    else:
        autoencoder_args = {}
    if model == "igukno":
        autoencoder_args.setdefault("resolution", problem_spec.train_spatial_discretization)
    kwargs["autoencoder_args"] = autoencoder_args
    model_cls = iGUKNO if model == "igukno" else GUKNO
    return model_cls(arch_config.koopman_dim, **kwargs)


def create_gukno(problem_spec: ProblemSpec, arch_config, *, rngs: nnx.Rngs | None = None):
    return _create_gukno_variant("gukno", problem_spec, arch_config, rngs=rngs)


def create_gukno_function(problem_spec: ProblemSpec, arch_config, *, rngs: nnx.Rngs | None = None):
    return _create_gukno_variant("gukno_function", problem_spec, arch_config, rngs=rngs)


def create_gukno_vector(problem_spec: ProblemSpec, arch_config, *, rngs: nnx.Rngs | None = None):
    return _create_gukno_variant("gukno_vector", problem_spec, arch_config, rngs=rngs)


def create_gukno_combined(problem_spec: ProblemSpec, arch_config, *, rngs: nnx.Rngs | None = None):
    return _create_gukno_variant("gukno_combined", problem_spec, arch_config, rngs=rngs)


def create_igukno(problem_spec: ProblemSpec, arch_config, *, rngs: nnx.Rngs | None = None):
    return _create_gukno_variant("igukno", problem_spec, arch_config, rngs=rngs)


def create_gukno2(problem_spec: ProblemSpec, arch_config, *, rngs: nnx.Rngs | None = None):
    if problem_spec.name != "nls":
        raise ValueError("gukno2 is only configured for the nls problem.")
    try:
        module = import_module("gukno.networks.gukno2")
    except ModuleNotFoundError as exc:
        raise ValueError(
            "gukno2 is requested, but gukno.networks.gukno2 is not available in this checkout."
        ) from exc

    rngs = _rngs_or_default(rngs)
    kernel_init = get_kernel_init(arch_config.kernel_init)
    return module.GUKNO(
        arch_config.koopman_dim,
        spatial_dims=problem_spec.spatial_dims,
        channels=problem_spec.train_channels,
        periodic_bcs=problem_spec.train_periodic_bcs,
        dropout=arch_config.koopman_dropout,
        rank=arch_config.koopman_rank,
        complex_valued=problem_spec.train_complex_valued,
        convert_complex_to_real=arch_config.convert_complex_to_real,
        stiefel_method=arch_config.stiefel_method,
        koopman_matrix=arch_config.koopman_matrix,
        gram_matrix=arch_config.gram_matrix,
        kernel_init=kernel_init,
        encoder_args=_fno_args(arch_config, include_norm=False),
        decoder_args=_fno_args(arch_config, include_norm=False),
        pooling_args={
            "pooling_type": arch_config.pooling_type,
            "network_type": arch_config.pooling_network_type,
        },
        positional_encoding_args={
            "random_fourier_features": arch_config.random_fourier_features,
        },
        temporal_resolution=problem_spec.train_temporal_resolution,
        rngs=rngs,
    )


def create_eno(problem_spec: ProblemSpec, arch_config, *, rngs: nnx.Rngs | None = None):
    if not problem_spec.eno_supported:
        raise ValueError(f"ENO is not configured for problem '{problem_spec.name}'.")
    rngs = _rngs_or_default(rngs)
    kernel_init = get_kernel_init(arch_config.kernel_init)
    return ENO(
        spatial_discretization=problem_spec.train_spatial_discretization,
        temporal_discretization=problem_spec.train_temporal_resolution,
        hidden_dim=arch_config.hidden_dim,
        num_layers=arch_config.num_layers,
        spatial_dims=problem_spec.spatial_dims,
        channels=problem_spec.eno_channels or problem_spec.train_channels,
        activation=get_activation_fn(arch_config.activation),
        kernel_init=kernel_init,
        x_domain=[[0.0, length] for length in problem_spec.domain],
        t_domain=[0.0, problem_spec.t_end_train],
        dt=problem_spec.train_dt,
        periodic=problem_spec.train_periodic_bcs,
        G=arch_config.G,
        t_max=problem_spec.t_end_train,
        rngs=rngs,
    )


MODEL_FACTORIES = {
    "eno": create_eno,
    "fno_stepper": create_fno_stepper,
    "hnko": create_hnko,
    "gukno": create_gukno,
    "gukno_function": create_gukno_function,
    "gukno_vector": create_gukno_vector,
    "gukno_combined": create_gukno_combined,
    "igukno": create_igukno,
    "gukno2": create_gukno2,
}


def get_model_factory(model: str):
    try:
        return MODEL_FACTORIES[model]
    except KeyError as exc:
        supported = ", ".join(sorted(MODEL_FACTORIES))
        raise ValueError(f"Unknown model '{model}'. Supported models: {supported}") from exc
