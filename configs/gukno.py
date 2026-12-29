from configs.common import get_config as get_common_config
import ml_collections


def get_config():
    """The shared GUKNO configuration."""
    config = get_common_config()
    config.model = "gukno"
    # Human-readable queue label only; it has no effect on model behavior.
    config.architecture_ablation_variant = "control"

    config.optim = optim = ml_collections.ConfigDict()
    optim.learning_rate = 1e-3
    optim.autoencoder_learning_rate = 3e-4
    optim.optimizer = "muon"
    optim.stiefel_learning_rate = 1e-4
    optim.conjugate_gradients = True
    optim.stiefel_conjugate_gradients = True
    optim.lr_schedule = "cosine"
    optim.warmup_steps = 1000
    # Number of post-warmup optimizer updates in the cosine decay. Once this
    # count is reached, Optax holds the alpha-scaled floor constant.
    optim.cosine_decay_steps = 50_000
    optim.cosine_alpha = 1e-3
    # Global cycle endpoints used only by ``cosine_warm_restarts``. Keeping
    # these in one schedule lets staged checkpoint resumes retain one global
    # optimizer-update counter.
    optim.cosine_restart_steps = ""
    # cosine_warm_restarts only: a linear ramp over the first updates of every
    # later cycle (0 jumps to the peak), and the factor on each cycle's peak.
    optim.cosine_restart_warmup_steps = 0
    optim.cosine_cycle_decay = 1.0
    # Each cycle decays to the next cycle's peak instead of restarting.
    optim.cosine_continuous = False
    optim.max_norm = 1.0
    optim.grad_accum_steps = 1

    config.arch = arch = ml_collections.ConfigDict()
    arch.kernel_init = "orthogonal"
    # "glow" (invertible) or "fno", which is trained with a reconstruction loss
    # and takes its size from the shared FNO settings, not ``autoencoder_args``.
    arch.autoencoder_type = "glow"
    arch.rollout_type = "physical"
    arch.stiefel_method = "muon"
    arch.hidden_dim = 96
    arch.num_layers = 3
    arch.modes = 16
    arch.spectral_conv_type = "factorized"
    arch.original_fno_backbone = False
    arch.shared_params = False
    arch.fno_channel_dropout = 0.0
    arch.pre_activation = False
    arch.norm = None
    arch.autoencoder_args = ml_collections.ConfigDict()
    arch.autoencoder_args.num_layers = 3
    arch.autoencoder_args.channel_lift = "zero_pad"
    arch.autoencoder_args.channel_mixing = "unitary_learnable"
    # These leaves make every lifting ablation directly CLI-configurable. A
    # non-positive hidden width selects floor((d_in + d_latent) / 2).
    arch.autoencoder_args.injective_trainable = True
    arch.autoencoder_args.injective_hidden_dim = -1
    arch.autoencoder_args.injective_activation_alpha = 0.3
    arch.autoencoder_args.free_mlp_hidden_dim = -1
    arch.autoencoder_args.free_mlp_activation_alpha = 0.3
    # Options of channel_lift="feature_init": learnable Fourier-multiplier
    # filters started at d/dx, d^2/dx^2, d^3/dx^3, with channels started as
    # derivatives and quadratic products of the field. ``input_scale`` divides
    # the field before the features (about the data's standard deviation).
    arch.autoencoder_args.fourier_bands = 8
    arch.autoencoder_args.cross_band_width = 16
    arch.autoencoder_args.cross_band_input_rms = 0.05
    arch.autoencoder_args.feature_lift_modes = 8
    arch.autoencoder_args.feature_lift_noise = 0.01
    arch.autoencoder_args.feature_lift_input_scale = 1.0
    # Bounds for the fixed and learnable SVD/diagonal mixing experiments. The
    # volume-preserving SVD uses their ratio as its condition number and
    # centers the log singular values at zero.
    arch.autoencoder_args.fixed_mixing_min_singular_value = 0.5
    arch.autoencoder_args.fixed_mixing_max_singular_value = 2.0
    arch.autoencoder_args.coupling_type = "additive"
    # Scale of the random initial output kernel of every coupling network. Zero
    # (the default) starts each block as the identity, so the pointwise Gram
    # starts at exactly rank one.
    arch.autoencoder_args.coupling_init_scale = 0.0
    # Elementwise invertible activation between Glow blocks ("none" or
    # "soft_leaky_relu"). Without it the stack is affine in the channels
    # apart from the couplings, which makes the pointwise Gram collapse easily.
    arch.autoencoder_args.inter_block_activation = "none"
    arch.autoencoder_args.inter_block_activation_alpha = 0.3
    arch.koopman_matrix = "unitary_factorized"
    arch.convert_complex_to_real = False
    arch.gram_matrix = True
    arch.koopman_dim = 96
    arch.koopman_rank = 0.70
    arch.koopman_dropout = 0.0
    arch.eigval_network = True
    arch.eigval_refresh_mode = "trajectory"
    # ``invariants`` uses the structural inactive coordinates together with
    # active modal powers, which are invariant under the latent phase action.
    arch.eigval_context_mode = "invariants"
    arch.eigval_network_type = "siren"
    arch.eigval_num_layers = 2
    arch.eigval_w0 = 30.0
    arch.eigval_w0_initial = 30.0
    arch.gram_identity_init = True
    # When false, the Cholesky leaves remain checkpointed model state but are
    # excluded from the optimizer. The default Gram is calibrated from the
    # training corpus (``config.gram_calibration`` below), so it is not trained.
    arch.gram_trainable = False
    arch.gram_dense_parameterization = False
    arch.gram_determinant_normalize = False
    # Optional normalization of the learned Gram factor. A positive spectral
    # condition maximum additionally floors its singular spectrum.
    arch.gram_spectral_normalize = False
    arch.gram_spectral_condition_max = 0.0
    arch.stiefel_dense_parameterization = False
    arch.dt = None
    arch.dt_koop = None

    config.evaluation.fourier_phase_bands = 0
    config.dataloader.noise = 0.0

    config.loss_fn = loss_fn = ml_collections.ConfigDict()
    # Empty preserves the absolute latent loss; otherwise normalize errors at
    # these horizons by EMA persistence MSE (physical supervision unchanged).
    loss_fn.latent_motion_horizons = ""
    loss_fn.latent_motion_floor = 1e-8
    loss_fn.error_metric = "mse"
    # "gram": latent prediction errors in the calibrated G-norm (see loss).
    loss_fn.latent_error_metric = "euclidean"
    loss_fn.koopman_steps = 1
    loss_fn.repeat_steps = 8
    loss_fn.backprop_steps = loss_fn.koopman_steps * loss_fn.repeat_steps
    loss_fn.rollout_paths = "4,4;8"
    # Objective totals and path fractions are normalized into ``weights`` by
    # the CLI update layer. Keeping these generic leaves in the maintained
    # config makes staged curricula self-contained and directly overridable.
    loss_fn.rollout_sampling_policy = "fixed"
    loss_fn.rollout_path_weights = "0.5,0.5"
    loss_fn.physical_prediction_weight = 10.0
    loss_fn.koopman_prediction_weight = 100.0
    loss_fn.truncate_rollout_boundaries = False
    # Memory only: recompute each rollout block in the backward pass.
    loss_fn.remat_rollout_blocks = False
    # Both objectives and both rollout paths remain active throughout
    # training. The NLS/KdV rollout-path sweep selected equal weighting of the
    # two-block and uninterrupted paths with full backpropagation.
    loss_fn.weights = {
        "physical_prediction_loss_path_4x4": 5.0,
        "physical_prediction_loss_path_8": 5.0,
        "koopman_prediction_loss_path_4x4": 50.0,
        "koopman_prediction_loss_path_8": 50.0,
    }
    loss_fn.eval_koopman_steps = 1
    loss_fn.koopman_ema_decay = 0.999
    # None: on for the FNO autoencoder, off for the invertible one.
    loss_fn.include_reconstruction = None
    loss_fn.autoencoder_loss_weight = 1.0
    # Trains only D_lift(E_lift(u)); all Glow coupling blocks are bypassed.
    loss_fn.lift_reconstruction_weight = 0.0
    loss_fn.gram_regularizer = "none"
    loss_fn.gram_regularizer_weight = 0.0
    loss_fn.gram_condition_max = 100.0
    # Optional closure loss for the injective latent manifold. A value such as
    # ``"1,8"`` scores E(D(K_t E(u))) against K_t E(u) at both horizons.
    loss_fn.latent_cycle_horizons = ""
    loss_fn.latent_cycle_weight = 0.0
    loss_fn.latent_cycle_projector = "online"
    # Encoder-facing rank floor for the actual weak observables:
    # gradients from this term reach the online dictionary.
    # ``mean`` uses spatial means; ``fourier`` pools signed low modes;
    # ``pointwise`` pools every grid point's latent vector, matching the
    # calibrated Gram. The latents of the training batch are used, so this
    # counters latent collapse (an effective rank near one).
    loss_fn.observable_rank_mode = "none"
    loss_fn.observable_rank_weight = 0.0
    loss_fn.observable_rank_target = 32.0
    loss_fn.observable_rank_centered = False
    # ``participation`` hinges the participation rank (zero gradient at exact
    # collapse); ``logdet`` hinges the mean log eigenvalue and keeps pushing.
    loss_fn.observable_rank_penalty = "logdet"
    # Relative eigenvalue below which a direction counts as empty for the
    # ``logdet`` penalty. Keep it near 1 / gram_calibration.condition_max: the
    # calibrated Gram's isotropic loading hides directions below that level.
    loss_fn.observable_rank_logdet_floor = 0.1
    loss_fn.observable_rank_max_mode = 4
    # Optional emphasis on the rank factorization's structural inactive
    # subspace, evaluated on true trajectories encoded by the EMA dictionary.
    loss_fn.invariant_regularizer = "none"
    loss_fn.invariant_regularizer_weight = 0.0
    loss_fn.invariant_min_variance_ratio = 0.075
    loss_fn.invariant_noncollapse_weight = 1.0
    # Optional direct constancy penalty on the action-conditioned frequencies.
    # It is active only with invariant_regularizer="action_drift".
    loss_fn.invariant_frequency_weight = 0.0


    # G is the Gram of the latent field under the training distribution,
    # E_mu[ mean_x z(x)^* z(x) ], not a learned parameter. It is recalibrated
    # from the training corpus during training. ``weighting="neural_stationary"`` reweights the corpus states
    # toward invariance under the flow (multi-lag weak stationarity);
    # ``"uniform"`` uses the corpus as it is. The logged
    # ``gram_calibration/*`` metrics report how invariant the result is.
    config.gram_calibration = calibration = ml_collections.ConfigDict()
    calibration.enabled = True
    calibration.strategy = "isotropic_condition"
    calibration.pooling = "pointwise"
    calibration.weighting = "neural_stationary"
    calibration.source_split = "train"
    calibration.encoder_source = "online"
    calibration.condition_max = 10.0
    calibration.warmup_steps = 2000
    calibration.every_steps = 5000
    # Off: the best-validation model keeps the G it was validated with, and
    # recalibrating afterwards would change it after selection.
    calibration.final_calibration = False
    calibration.batch_size = 32
    calibration.max_batches = 16
    calibration.encode_batch_size = 64
    calibration.seed = 0
    calibration.stationarity_lags = "1,2,4,8"
    # Fraction of the calibration trajectories held out from the weight fit and
    # used to measure how well the weights generalize.
    calibration.holdout_fraction = 0.2
    calibration.measure_hidden_dim = 64
    calibration.measure_num_steps = 500
    calibration.measure_learning_rate = 3e-3
    calibration.measure_batch_size = 4096
    calibration.measure_entropy_weight = 10.0
    calibration.measure_ess_min_fraction = 0.25
    calibration.measure_ess_weight = 1.0
    calibration.measure_logit_clip = 5.0
    calibration.measure_critic_features = 64
    calibration.measure_seed = 1729

    return config
