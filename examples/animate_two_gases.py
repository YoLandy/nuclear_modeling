"""Reproduce the two-gas animation from the README."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.ticker import MaxNLocator
from PIL import Image

from gas_relaxation import GridSpec, SimulationConfig, Species, simulate

GRID = GridSpec((24, 24, 24), cutoff=6.84)
CONFIG = SimulationConfig(
    species_a=Species(1, 0.5, 2.0, 0, GRID),
    species_b=Species(2, 0.5, 0.9, 0, GRID),
    steps=6000,
    samples=20_000,
    dt=1e-3,
    record_every=20,
    seed=0,
    include_self_collisions=True,
)


def central_slice(grid, values):
    """Interpolate between the nearest planes on either side of pz = 0."""
    points = grid.points.reshape(*grid.spec.shape, 3)
    pz = points[0, 0, :, 2]
    upper = int(np.searchsorted(pz, 0, side="right"))
    lower = upper - 1
    weight = -pz[lower] / (pz[upper] - pz[lower])
    f = values.reshape(grid.spec.shape)
    return (1 - weight) * f[:, :, lower] + weight * f[:, :, upper]


def draw_surface(ax, gas, moments, grid, z, zmax, color):
    points = grid.points.reshape(*grid.spec.shape, 3)
    bulk = sum(p * p for p in moments.momentum) / (2 * gas.mass * moments.concentration)
    temperature = 2 * (moments.energy - bulk) / (3 * moments.concentration)
    ax.clear()
    ax.plot_surface(
        points[:, :, 0, 0],
        points[:, :, 0, 1],
        z,
        color=color,
        edgecolor=(1, 1, 1, 0.24),
        linewidth=0.3,
        rstride=1,
        cstride=1,
    )
    ax.set(xlim=(-5.4, 5.4), ylim=(-5.4, 5.4), zlim=(0, zmax), xlabel=r"$p_x$", ylabel=r"$p_y$")
    ax.set_zlabel(r"$f(p_x,p_y,0)$", labelpad=5)
    ax.set_title(f"Масса {gas.mass:g}, T = {temperature:.3f}", fontsize=11, pad=0)
    ax.set_box_aspect((1, 1, 0.7))
    ax.view_init(elev=28, azim=-54)
    ax.set_xticks([-4, 0, 4])
    ax.set_yticks([-4, 0, 4])
    ax.zaxis.set_major_locator(MaxNLocator(4, prune="lower"))
    ax.tick_params(labelsize=8)


def animate(config: SimulationConfig, output: Path) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    result = simulate(config, capture_distributions=True)
    last = len(result.history) - 1
    indices = sorted(
        {
            i
            for i in (*range(0, 81, 2), *range(85, 151, 5), *range(160, last, 14), last)
            if i <= last
        }
    )
    grids = result.a.grid, result.b.grid
    surfaces = [
        (
            central_slice(grids[0], result.distribution_history[i].a),
            central_slice(grids[1], result.distribution_history[i].b),
        )
        for i in indices
    ]
    zmax = 1.04 * max(surface.max() for pair in surfaces for surface in pair)

    fig = plt.figure(figsize=(9, 4.5), dpi=105)
    axes = fig.add_subplot(121, projection="3d"), fig.add_subplot(122, projection="3d")
    fig.subplots_adjust(left=0.025, right=0.94, bottom=0.015, top=0.84, wspace=0.13)
    rgb = []
    for i, pair in zip(indices, surfaces):
        row = result.history[i]
        fig.suptitle(f"Релаксация смеси, t = {row.time:.2f}", fontsize=15, y=0.963)
        draw_surface(axes[0], config.species_a, row.a, grids[0], pair[0], zmax, "#3673ae")
        draw_surface(axes[1], config.species_b, row.b, grids[1], pair[1], zmax, "#d1773c")
        fig.canvas.draw()
        rgb.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB"))
    plt.close(fig)

    preview_indices = np.linspace(0, len(rgb) - 1, 5, dtype=int)
    preview = Image.new("RGB", (rgb[0].width, rgb[0].height * len(preview_indices)))
    for row, i in enumerate(preview_indices):
        preview.paste(rgb[i], (0, row * rgb[0].height))
    palette = preview.quantize(colors=192)
    frames = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in rgb]
    duration = [90] * len(frames)
    duration[0], duration[-1] = 550, 1050
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as file:
        frames[0].save(
            file,
            format="GIF",
            save_all=True,
            append_images=frames[1:],
            duration=duration,
            loop=0,
            optimize=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/two_gas_relaxation/replay.gif"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    animate(CONFIG, args.output)
