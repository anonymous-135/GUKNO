#!/usr/bin/env python3
"""Make the README animation: GUKNO predictions of KdV, NLS and ZK in one row.

Shows trajectory 0 of ``highdef_test`` (the paper's fixed test trajectory) and the
first seed of the final models, rolled out from the initial state alone. Solid
lines and the ZK colours are predictions; dashed lines and the ZK contours are the
reference solution. Writes ``docs/figures/predictions_{light,dark}.webp``.

The stored test set ends at t = 1, so first solve the same trajectory for longer,
with the test set's solver, grid and time step (needs the ``jax_irk`` package):

    R=outputs/readme_animation/reference
    A="--split highdef_test --total_samples 1 --nx 512 --nt 2561 --t_end 5 --temporal_skips 8"
    uv run python generate_data/generate_kdv.py --output_dir $R/kdv $A --spatial_skips 1
    uv run python generate_data/generate_nls.py --output_dir $R/nls $A --spatial_skips 1
    uv run python generate_data/generate_zk.py --output_dir $R/zk $A --ny 512 --spatial_skips 4
    uv run python scripts/readme_animation.py

Predictions are cached in ``outputs/readme_animation``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from examples.utils.model_ids import model_path_from_id  # noqa: E402

REFERENCE = ROOT / "outputs" / "readme_animation" / "reference"
PROBLEMS = ("kdv", "nls", "zk")
TIME_CHUNK = 8

THEMES = {
    "light": {"surface": "#ffffff", "ink": "#1f2328", "muted": "#8c959f", "line": "#2a78d6",
              "line2": "#eb6834"},
    "dark": {"surface": "#0d1117", "ink": "#e6edf3", "muted": "#6e7681", "line": "#3987e5",
             "line2": "#d95926"},
}


def load_reference(problem: str, t_end: float) -> tuple[np.ndarray, np.ndarray]:
    """Times and the physical-space solution, (time, *space, 1), up to t_end."""
    import grain
    from safetensors.numpy import load

    from examples.utils.data import DATASETS

    metadata = json.loads((REFERENCE / problem / "highdef_test_metadata.json").read_text())
    paths = sorted(str(p) for p in (REFERENCE / problem).glob("highdef_test_*.array_record"))
    u = DATASETS[problem].decode(load(grain.sources.ArrayRecordDataSource(paths)[0]), 1, 1)
    t = metadata["stored_dt"] * np.arange(len(u))
    keep = t <= t_end + 1e-6
    return t[keep], u[keep]


def predict(problem: str, model_path: Path, t_end: float) -> dict[str, np.ndarray]:
    """Physical-space prediction and reference at the stored times."""
    import jax.numpy as jnp

    from examples.utils.model_io import load_model_export

    t, true = load_reference(problem, t_end)  # these three problems are not standardized
    model, u0 = load_model_export(model_path), jnp.asarray(true[:1])
    chunks = [np.asarray(model.inference(u0, jnp.asarray(t[i:i + TIME_CHUNK], jnp.float32)))
              for i in range(1, len(t), TIME_CHUNK)]
    pred = np.concatenate([true[None, :1], *chunks], axis=1).reshape(true.shape)
    out = {"t": t, "pred": pred[..., 0], "true": true[..., 0]}
    for time in range(1, int(t_end) + 1):
        i = int(np.argmin(np.abs(t - time)))
        error = np.linalg.norm(pred[i] - true[i]) / np.linalg.norm(true[i])
        print(f"{problem}: relative L2 error {error:.2%} at t = {t[i]:g}", flush=True)
    return out


def upsample(u: np.ndarray, factor: int = 4) -> np.ndarray:
    """Fourier interpolation of one periodic 2D field, for display only."""
    from scipy.signal import resample

    for axis in (0, 1):
        u = resample(u, factor * u.shape[axis], axis=axis)
    return u


def render(data: dict[str, dict[str, np.ndarray]], theme: dict[str, str], dpi: int):
    """One RGB image per time."""
    import cmap
    import matplotlib
    matplotlib.use("agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from PIL import Image

    plt.rcParams.update({"font.size": 11, "text.color": theme["ink"],
                         "mathtext.fontset": "cm"})
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), dpi=dpi, facecolor=theme["surface"],
                             width_ratios=(1.35, 1.35, 1))
    fig.subplots_adjust(left=0.012, right=0.988, top=0.89, bottom=0.12, wspace=0.05)

    updates = []
    panels = [("KdV (1D)", data["kdv"], [(np.real, "line")]),
              ("NLS (1D, complex)", data["nls"], [(np.real, "line"), (np.imag, "line2")])]
    for ax, (title, d, parts) in zip(axes, panels):
        x = np.linspace(0, 1, d["pred"].shape[-1], endpoint=False)
        limit = 1.1 * max(np.abs(part(d[k])).max() for part, _ in parts for k in ("pred", "true"))
        ax.set(xlim=(0, 1), ylim=(-limit, limit))
        ax.axhline(0, color=theme["muted"], lw=0.6, alpha=0.5)
        for part, color in parts:
            pred, true = part(d["pred"]), part(d["true"])
            p, = ax.plot(x, pred[0], color=theme[color], lw=3, solid_capstyle="round")
            r, = ax.plot(x, true[0], color=theme["ink"], lw=1.1, ls=(0, (4, 3)))
            updates.append(lambda i, p=p, r=r, a=pred, b=true: (p.set_ydata(a[i]),
                                                                r.set_ydata(b[i])))
        ax.set_title(title, fontsize=11)

    ax, d = axes[2], data["zk"]
    limit = np.abs(d["true"]).max()
    image = ax.imshow(upsample(d["pred"][0]), origin="lower", extent=(0, 1, 0, 1), vmin=-limit, vmax=limit,
                      cmap=cmap.Colormap("cmocean:balance").to_mpl(), interpolation="bilinear",
                      aspect="auto")
    levels = limit * np.array([-0.6, -0.3, 0.3, 0.6])
    x = (np.arange(d["true"].shape[-1]) + 0.5) / d["true"].shape[-1]
    contours = []

    def update_zk(i):
        image.set_data(upsample(d["pred"][i]))
        while contours:
            contours.pop().remove()
        contours.append(ax.contour(x, x, d["true"][i], levels=levels, colors="#1f2328",
                                   linewidths=0.8, linestyles="dashed"))

    updates.append(update_zk)
    ax.set_title("ZK (2D)", fontsize=11)

    for ax in axes:
        ax.set(xticks=[], yticks=[], facecolor=theme["surface"])
        for spine in ax.spines.values():
            spine.set(color=theme["muted"], linewidth=0.6)

    def legend(ax, entries):
        fig.legend(handles=[Line2D([], [], color=theme[c], lw=lw, ls=ls, label=label)
                            for label, c, lw, ls in entries],
                   loc="lower left", bbox_to_anchor=(ax.get_position().x0 - 0.007, -0.02),
                   ncols=2, frameon=False, labelcolor=theme["ink"], fontsize=10)

    legend(axes[0], [("GUKNO", "line", 3, "-"), ("reference", "ink", 1.1, (0, (4, 3)))])
    legend(axes[1], [("real part", "line", 3, "-"), ("imaginary part", "line2", 3, "-")])
    clock = fig.text(0.988, 0.035, "", ha="right", fontsize=11)

    images = []
    for i, t in enumerate(data["kdv"]["t"]):
        for update in updates:
            update(i)
        clock.set_text(f"$t = {t:.2f}$")
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    plt.close(fig)
    return images


def save_animation(images, path: Path, frame_ms: int, hold_ms: int,
                   quality: int) -> None:
    """Animated WebP: a fraction of the size of a GIF, and GitHub shows it like one."""
    durations = [frame_ms] * len(images)
    durations[0] = durations[-1] = hold_ms
    path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(path, save_all=True, append_images=images[1:], duration=durations, loop=0,
                   quality=quality, method=6)
    print(f"{path}: {len(images)} frames, {path.stat().st_size / 1e6:.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for problem in PROBLEMS:
        parser.add_argument(f"--{problem}", type=Path, help="model metadata (.json)",
                            default=model_path_from_id(ROOT, f"gukno_{problem}_tune_{problem}_final_seed0_s0"))
    parser.add_argument("--t-end", type=float, default=5.0)
    parser.add_argument("--stride", type=int, default=2, help="show every n-th stored time")
    parser.add_argument("--frame-ms", type=int, default=80)
    parser.add_argument("--dpi", type=int, default=200, help="the figure is 10 inches wide")
    parser.add_argument("--quality", type=int, default=60, help="WebP quality, 0 to 100")
    parser.add_argument("--hold-ms", type=int, default=900, help="pause on the first and last frame")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "figures")
    parser.add_argument("--recompute", action="store_true", help="ignore cached predictions")
    args = parser.parse_args()

    data = {}
    for problem in PROBLEMS:
        model_path = getattr(args, problem)
        cache = ROOT / "outputs" / "readme_animation" / f"{model_path.stem}_t{args.t_end:g}.npz"
        if args.recompute or not cache.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, **predict(problem, model_path, args.t_end))
        with np.load(cache) as f:
            data[problem] = {key: f[key][::args.stride] for key in f.files}
    for name, theme in THEMES.items():
        save_animation(render(data, theme, args.dpi), args.out / f"predictions_{name}.webp",
                       args.frame_ms, args.hold_ms, args.quality)


if __name__ == "__main__":
    main()
