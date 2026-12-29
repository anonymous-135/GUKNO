"""Latent-evolution Adapters and Koopman operator implementations."""

from .koopman import (
    KOOPMAN_MATRIX_TYPES,
    DiscreteKoopmanMatrix,
    UnconstrainedDiscreteKoopmanMatrix,
    is_discrete_koopman,
    make_koopman_matrix,
)
from .koopman_evolution import (
    FunctionLatentEvolutionNetwork,
    aggregate_latent,
)

__all__ = [
    "DiscreteKoopmanMatrix",
    "FunctionLatentEvolutionNetwork",
    "KOOPMAN_MATRIX_TYPES",
    "UnconstrainedDiscreteKoopmanMatrix",
    "aggregate_latent",
    "is_discrete_koopman",
    "make_koopman_matrix",
]
