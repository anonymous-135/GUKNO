"""Write a ``jax.export`` file for a saved model.

Run from the repository root, for example:

    uv run python scripts/export_model.py models/<name>.json --num_steps 64

Load the result with only JAX and flatbuffers installed:

    from jax import export
    with open("<name>.jaxexport", "rb") as file:
        rollout = export.deserialize(bytearray(file.read()))
    predictions = rollout.call(u0)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path, help="The model's .json file.")
    parser.add_argument("--num_steps", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--platforms", default="cpu,cuda")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    from examples.utils.model_io import export_rollout

    path, difference = export_rollout(
        args.model.resolve(),
        None if args.output is None else args.output.resolve(),
        num_steps=args.num_steps,
        batch_size=args.batch_size,
        platforms=tuple(args.platforms.split(",")),
    )
    print(f"Saved {path} (relative difference from the model {difference:.1e})")


if __name__ == "__main__":
    main()
