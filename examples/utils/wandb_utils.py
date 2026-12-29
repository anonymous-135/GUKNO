def get_wandb_tags(config):
    """Generates a list of tags for wandb based on the configuration."""
    # Use config.model if available, otherwise default to "GUKNO"
    model_name = getattr(config, "model", "GUKNO")
    tags = [model_name]

    # Loss function settings
    if (
        hasattr(config.loss_fn, "time_marching")
        and config.loss_fn.time_marching
        and hasattr(config.loss_fn, "windows")
        and config.loss_fn.windows > 1
    ):
        tags.append("TimeMarching")
        tags.append(f"{config.loss_fn.windows} windows")
    # Architecture settings
    if hasattr(config.arch, "original_fno_backbone") and config.arch.original_fno_backbone:
        tags.append("Original FNO")
    if hasattr(config.arch, "koopman_dim"):
        tags.append(f"{config.arch.koopman_dim} koopman_dim")
    if hasattr(config.arch, "koopman_rank") and config.arch.koopman_rank is not None:
        tags.append(f"{config.arch.koopman_rank} koopman_rank")
    if hasattr(config.arch, "modes"):
        tags.append(f"{config.arch.modes} modes")
    if hasattr(config.arch, "gram_matrix") and config.arch.gram_matrix:
        tags.append("Gram Matrix")
    koopman_matrix = getattr(config.arch, "koopman_matrix", "")
    matrix_tags = {
        "unitary_factorized": "Unitary Factorized Koopman Matrix",
        "orthogonal_factorized": "Orthogonal Factorized Koopman Matrix",
        "unitary": "Unitary Discrete Koopman Matrix",
        "orthogonal": "Orthogonal Discrete Koopman Matrix",
        "unconstrained_complex": "Unconstrained Complex Koopman Matrix",
        "unconstrained_orthogonal": "Unconstrained Real Koopman Matrix",
    }
    if koopman_matrix in matrix_tags:
        tags.append(matrix_tags[koopman_matrix])
    if hasattr(config.arch, "stiefel_method") and config.arch.stiefel_method:
        tags.append(f"{config.arch.stiefel_method} method")
    if "unitary" in koopman_matrix or "complex" in koopman_matrix:
        tags.append("Complex Observables")
        tags.append("Complex Weights")
    if hasattr(config.arch, "convert_complex_to_real") and config.arch.convert_complex_to_real:
        tags.append("Convert Complex to Real")
    if hasattr(config.arch, "koopman_dropout") and config.arch.koopman_dropout:
        tags.append(f"{config.arch.koopman_dropout} koopman_dropout")

    # Eigenvalue network
    if hasattr(config.arch, "eigval_network") and config.arch.eigval_network:
        tags.append("Eigenvalue Network")
    else:
        tags.append("No Eigenvalue Network")

    return tags
