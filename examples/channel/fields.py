"""Plot longitudinal concentration, temperature and streamlines from channel fields.npz."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import colors, patheffects
from matplotlib.ticker import FuncFormatter

from gas_relaxation.postprocessing.sections import longitudinal, time_indices

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXTENT = (-1.5, 2.5, -1, 1)
OUTLINE = np.array(
    [
        [-1.5, -1],
        [0, -1],
        [0, -0.5],
        [1, -0.5],
        [1, -1],
        [2.5, -1],
        [2.5, 1],
        [1, 1],
        [1, 0.5],
        [0, 0.5],
        [0, 1],
        [-1.5, 1],
        [-1.5, -1],
    ]
)
HEADINGS = ("Концентрация $n$", "Температура $T$", r"Скорость $|\mathbf{u}|$")
INK = "#193046"
VACUUM = "#d6dbe0"
FORMAT = FuncFormatter(lambda x, _: f"{x:.3g}".replace(".", ",").replace("-", "−"))


def load_frames(path, times):
    """Select exact saved times and derive the section from the recorded mesh."""
    with np.load(path, allow_pickle=False) as archive:
        available = archive["times"]
        index = time_indices(available, times)
        data = {key: archive[key][index] for key in ("density", "velocity", "temperature")}
        resolution = int(archive["resolution"])
        data.update(centers=archive["centers"], resolution=resolution)
    return available[index], longitudinal(data), resolution


def scales(frames):
    """Use a common colour scale per column, including every selected gas cell."""
    temperature = frames[:, 1]
    temperature = temperature[np.isfinite(temperature)]
    cold = min(0.9, temperature.min(initial=1.0))
    hot = max(1.1, temperature.max(initial=1.0))
    speed = np.nanmax(frames[:, 2], initial=0)
    speed_map = colors.LinearSegmentedColormap.from_list(
        "speed", ["#f5f9fc", "#c4ece9", "#75cdc3", "#36a0b2", "#23638a"]
    )
    return (
        (plt.colormaps["Blues"], colors.PowerNorm(0.5, 0, max(1.0, np.nanmax(frames[:, 0])))),
        (plt.colormaps["RdBu_r"], colors.TwoSlopeNorm(1, cold, hot)),
        (speed_map, colors.PowerNorm(0.5, 0, speed if speed > 1e-12 else 1.0)),
    )


def draw_lines(ax, ux, uy):
    """Seed symmetric pairs on the projected field. Mask walls and vacuum."""
    if np.nanmax(np.hypot(ux, uy), initial=0) < 1e-12:
        return
    r = len(ux) // 2
    x = (np.arange(4 * r) + 0.5) / r - 1.5
    y = (np.arange(2 * r) + 0.5) / r - 1
    offsets = np.linspace(0, y[-1], 8)[1:]
    levels = np.r_[0.0, np.column_stack((offsets, -offsets)).ravel()]
    seeds = [
        (xx, yy)
        for xx in (0.5, x[0], x[-1], -0.2, 1.2, 1.8)
        for yy in levels
        if xx != 0.5 or abs(yy) < 0.5
    ]
    stream = ax.streamplot(
        x,
        y,
        np.ma.masked_invalid(ux),
        np.ma.masked_invalid(uy),
        color=INK,
        linewidth=0.7,
        density=(29 / 30, 15 / 30),
        start_points=seeds,
        arrowsize=0.75,
        minlength=0.115,
    )
    effect = [patheffects.withStroke(linewidth=1.6, foreground="#ffffffbd")]
    stream.lines.set_path_effects(effect)
    for patch in ax.patches:
        patch.set_path_effects(effect)


def plot_fields(path, output, times=None):
    times, frames, resolution = load_frames(path, times)
    height = 2.0 * len(times) + 2.2
    fig = plt.figure(figsize=(12.5, height))
    grid = fig.add_gridspec(
        len(times) + 1,
        3,
        height_ratios=[0.13] + [1.85] * len(times),
        top=1 - 0.9 / height,
        bottom=0.9 / height,
        left=0.1,
        right=0.98,
        wspace=0.075,
        hspace=0.16,
    )
    fig.text(
        0.025,
        1 - 0.27 / height,
        "Свободномолекулярное течение через канал",
        fontsize=16,
        weight="bold",
        color=INK,
        va="center",
    )
    fig.text(
        0.98,
        1 - 0.27 / height,
        f"Продольное сечение  $z/W=1/{2 * resolution}$",
        ha="right",
        fontsize=12,
        color=INK,
        va="center",
    )

    for col, (cmap, norm) in enumerate(scales(frames)):
        axis = fig.add_subplot(grid[0, col])
        axis.set_title(HEADINGS[col], fontsize=12, color=INK)
        bar = fig.colorbar(
            matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap),
            cax=axis,
            orientation="horizontal",
            ticks=norm.inverse(np.linspace(0, 1, 5)),
            format=FORMAT,
        )
        bar.ax.tick_params(length=2, pad=2, labelsize=9, colors=INK)
        bar.outline.set_linewidth(0.4)
        bar.ax.get_xticklabels()[0].set_ha("left")
        bar.ax.get_xticklabels()[-1].set_ha("right")
        for row, (time, frame) in enumerate(zip(times, frames, strict=True)):
            ax = fig.add_subplot(grid[row + 1, col])
            rgba = cmap(norm(frame[col]))
            if col:
                rgba[frame[0] == 0] = colors.to_rgba(VACUUM)
            ax.imshow(rgba, extent=EXTENT, interpolation="nearest", origin="lower")
            if col == 2:
                draw_lines(ax, frame[3], frame[4])
            ax.plot(*OUTLINE.T, color=INK, lw=0.85, clip_on=False)
            ax.set(xlim=EXTENT[:2], ylim=EXTENT[2:], xticks=[-1.5, 0, 1, 2.5], yticks=[-1, 0, 1])
            ax.spines[:].set_visible(False)
            bottom = row == len(times) - 1
            ax.tick_params(
                bottom=bottom,
                labelbottom=bottom,
                left=col == 0,
                labelleft=col == 0,
                length=2.5,
                labelsize=9,
                pad=3,
                colors=INK,
            )
            ax.xaxis.set_major_formatter(FORMAT)
            ax.yaxis.set_major_formatter(FORMAT)
            if bottom:
                ax.get_xticklabels()[0].set_ha("left")
                ax.get_xticklabels()[-1].set_ha("right")
                ax.set_xlabel("$x/W$", labelpad=1, color=INK)
            if col == 0:
                ax.text(
                    -0.1,
                    0.5,
                    f"t = {time:g}".replace(".", ","),
                    transform=ax.transAxes,
                    va="center",
                    ha="right",
                    fontsize=11,
                    color=INK,
                    weight="bold",
                )
                if row == 0:
                    ax.text(-0.08, 1.09, "$y/W$", transform=ax.transAxes, ha="center", color=INK)

    note = r"Линии тока построены по проекции $(u_x,u_y)$ в каждый момент времени."
    if np.any(frames[:, 0] == 0):
        note += " Серым отмечен вакуум, где температура и скорость не определены."
    fig.text(0.025, 0.18 / height, note, fontsize=10, color=INK)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=145, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="The fields.npz archive from examples.channel.run")
    parser.add_argument("--output", type=Path, help="Default: fields.png alongside the archive")
    parser.add_argument("--times", nargs="+", type=float, help="Exact saved times to plot")
    args = parser.parse_args()
    output = args.output or args.path.with_suffix(".png")
    try:
        plot_fields(args.path, output, args.times)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
