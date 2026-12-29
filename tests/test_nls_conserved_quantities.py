from __future__ import annotations

from pathlib import Path
import sys

import jax.numpy as jnp
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples.nls.conserved_quantities import P
from examples.utils.evaluation import _batch_metric_squares
from examples.utils.problem_specs import get_problem_spec
from examples.utils.training import METRIC_NAME_ALIASES


def test_nls_momentum_matches_plane_wave_invariant():
    num_points = 64
    domain_length = 2.0 * np.pi
    wave_number = 3
    x = jnp.linspace(0.0, domain_length, num_points, endpoint=False)
    u = jnp.exp(1j * wave_number * x)[None, None, :, None]

    momentum = P(u, dx=domain_length / num_points, axes=(-2,))
    spacing = domain_length / num_points
    phase_increment = wave_number * spacing
    modified_wave_number = (
        8.0 * np.sin(phase_increment) - np.sin(2.0 * phase_increment)
    ) / (6.0 * spacing)

    np.testing.assert_allclose(
        momentum,
        modified_wave_number * domain_length,
        rtol=2e-5,
        atol=2e-5,
    )


def test_nls_problem_spec_logs_momentum_as_P():
    spec = get_problem_spec("nls")
    labels = {quantity.label for quantity in spec.conserved_quantities}

    assert r"$\mathcal{P}$" in labels
    assert METRIC_NAME_ALIASES[r"$\mathcal{P}$"] == "P"

    num_points = 16
    x = jnp.linspace(0.0, 2.0 * jnp.pi, num_points, endpoint=False)
    initial = jnp.exp(2j * x)[None, :, None]
    trajectory = jnp.broadcast_to(initial[:, None], (1, 3, num_points, 1))
    metrics = _batch_metric_squares(
        spec=spec,
        u_pred=trajectory,
        u_target=trajectory,
        u0_physical=initial,
    )

    assert r"$\mathcal{P}$" in metrics
