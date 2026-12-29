import ml_collections


def get_config():
    """Get shared runtime settings for experiment configs."""
    config = ml_collections.ConfigDict()
    config.num_steps = 5000
    config.seed = 0
    config.pickle = True  # Whether to pickle the model.

    # Run controls
    config.training = training = ml_collections.ConfigDict()
    training.log_every_steps = 1000
    # Select the final inference/pickle model from the lowest validation loss
    # observed during training. If no validation pass occurs, use the final
    # evaluation iterate as a fallback.
    training.select_best_model = True
    training.best_model_metric = "val/total_loss"
    # Stored with the best model; a resumed run under another scope (a later
    # curriculum stage of a model whose metric name does not name the horizon)
    # starts its best-model search afresh.
    training.best_model_scope = ""
    # Optional resumable early stopping. It is disabled for ordinary runs and
    # enabled only by the final stage of the default GUKNO curriculum.
    training.early_stopping_enabled = False
    training.early_stopping_metric = ""
    training.early_stopping_start_step = 0
    training.early_stopping_patience_steps = 10_000
    training.early_stopping_min_relative_delta = 1e-3
    training.validate_at_start = False
    # Optional parameter-only warm start. The optimizer, EMA, RNG, and data
    # iterator are initialized for the new run. Existing run checkpoints take
    # precedence, making staged fine-tuning safely resumable.
    training.initial_model_path = ""
    # Numerical cleanup for matrices maintained by a direct Stiefel optimizer.
    # Set the interval to 0 or None to opt out.
    training.stiefel_projection_every_steps = 100
    training.stiefel_projection_method = "taylor_degree2"
    training.stiefel_projection_iterations = 1
    training.count_params = False
    # Data parallelism: split each batch over this many visible devices
    # (CUDA_VISIBLE_DEVICES). The update is the same as on one device; the
    # batch size must be divisible by it.
    training.data_parallel_devices = 1
    training.compilation_cache_dir = "outputs/jax_compilation_cache"
    training.compilation_cache_max_size_gb = 20

    # Batch size is shared by all models; rollout length and noise are not.
    config.dataloader = dataloader = ml_collections.ConfigDict()
    dataloader.batch_size = 32
    # Negative values retain the training setting. Validation deliberately
    # keeps a partial final batch; metrics are aggregated by sample count.
    dataloader.validation_batch_size = -1
    dataloader.validation_seed = -1
    dataloader.validation_drop_remainder = False
    # Some problem specs historically interpreted batch_size as an effective
    # batch and capped the physical batch automatically. Explicit curriculum
    # recipes disable this compatibility behavior.
    dataloader.apply_problem_batch_size_cap = True

    # Checkpointing
    config.checkpointing = checkpointing = ml_collections.ConfigDict()
    checkpointing.enabled = True
    checkpointing.load = True
    # The two latest checkpoints are kept, for resumption only. The exact final
    # step is saved separately even when it is off-interval.
    checkpointing.save_interval_steps = 10_000

    config.progress_bar = progress_bar = ml_collections.ConfigDict()
    progress_bar.enabled = True
    progress_bar.type = "tqdm"
    progress_bar.mode = "compact" # full/compact/minimal
    progress_bar.refresh_per_second = 2
    progress_bar.show_resources = False
    progress_bar.resource_refresh_seconds = 2.0
    progress_bar.transient = False

    # Final evaluation uses every trajectory on the validation split's native
    # space-time grid. Top-level validation metrics come from block-latent;
    # the per-step physical re-encoding path is logged alongside it.
    config.evaluation = evaluation = ml_collections.ConfigDict()
    evaluation.preferred_rollout_path = "block-latent"
    evaluation.batch_size = -1  # -1: reuse dataloader.batch_size
    evaluation.one_latent_microbatch_size = -1
    evaluation.block_latent_microbatch_size = 2
    # Target-free diagnostics at physical decode/re-encode boundaries. This
    # is disabled by default because it performs an additional rollout pass.
    evaluation.boundary_instrumentation = False
    evaluation.boundary_instrumentation_max_batches = -1

    # Weights & Biases
    config.wandb = wandb = ml_collections.ConfigDict()
    wandb.enabled = True
    # W&B groups collect replicate runs (for example, runs differing only by
    # seed). ``None`` leaves grouping disabled for ordinary training.
    wandb.group = None

    return config
