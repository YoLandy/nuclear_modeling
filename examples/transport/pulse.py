"""Compare upwind and TVD minmod with a free-streaming periodic pulse."""

import argparse
from math import erfc, sqrt
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

from gas_relaxation import GridSpec, Species, solve_periodic_transport

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CELLS = 96
LENGTH = 1.0
PULSE_FIRST, PULSE_STOP = 52, 73
PULSE_LEFT, PULSE_RIGHT = PULSE_FIRST * LENGTH / CELLS, PULSE_STOP * LENGTH / CELLS
BACKGROUND, AMPLITUDE = 0.25, 1.0
GAUSSIAN_TAIL = np.vectorize(erfc, otypes=[float])
GAS = Species(1.0, 1.0, 0.018, 0.7, GridSpec((1024, 3, 3), 1.6))
FACES = np.linspace(0, LENGTH, CELLS + 1)
X_PLOT = np.linspace(0, LENGTH, 1501)
SCHEMES = {"upwind": ("1-й порядок", "#cb541b"), "tvd": ("TVD minmod", "#006fae")}


def exact_density(x, time):
    """Integrate the transported pulse against the continuous Maxwellian for time > 0."""
    # For the times shown, the omitted periodic images are beyond 16 Gaussian standard deviations.
    images = np.arange(-3, 4) * LENGTH
    position = x[..., None] - GAS.drift_x * time - images
    scale = sqrt(2 * GAS.temperature / GAS.mass) * time
    probability = (
        GAUSSIAN_TAIL((PULSE_LEFT - position) / scale)
        - GAUSSIAN_TAIL((PULSE_RIGHT - position) / scale)
    ) / 2
    return BACKGROUND + AMPLITUDE * probability.sum(axis=-1)


def compare(times):
    """Use the same time intervals and CFL bound in both calls to the solver."""
    initial = np.full(CELLS, BACKGROUND)
    initial[PULSE_FIRST:PULSE_STOP] += AMPLITUDE

    # Integrate the continuous Maxwellian reference over the finite-volume cells.
    nodes, weights = np.polynomial.legendre.leggauss(16)
    dx = LENGTH / CELLS
    x = FACES[:-1, None] + 0.5 * dx * (1 + nodes)
    reference = np.stack([initial] + [0.5 * (exact_density(x, t) @ weights) for t in times[1:]])
    np.testing.assert_allclose(dx * reference.sum(axis=1), dx * initial.sum(), rtol=0, atol=1e-12)

    densities, errors = {}, {}
    for scheme in SCHEMES:
        snapshots = solve_periodic_transport(
            GAS,
            initial,
            length=LENGTH,
            times=times,
            cfl=0.85,
            scheme=scheme,
        ).snapshots
        density = np.stack([s.density for s in snapshots])
        if np.any(density < initial.min() - 1e-12) or np.any(density > initial.max() + 1e-12):
            raise RuntimeError(f"Density outside the initial bounds for {scheme}.")
        if not all(s.minimum_distribution >= 0 for s in snapshots):
            raise RuntimeError(f"Invalid distribution for {scheme}.")
        number = np.array([s.particle_number for s in snapshots])
        np.testing.assert_allclose(number, dx * initial.sum(), rtol=0, atol=1e-12)
        print(f"{scheme}: max particle number drift = {np.max(np.abs(number - number[0])):.3e}")
        densities[scheme] = density
        errors[scheme] = np.mean(np.abs(density - reference), axis=1)
    return densities, errors


def setup_axes(ax):
    ax.grid(color="#e0e6ea", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(lambda v, _: f"{v:g}".replace(".", ","))


def profile(ax, times, densities, index):
    setup_axes(ax)
    ax.set(xlim=(0, LENGTH), ylim=(0.16, 1.34), xlabel="Координата x", ylabel="Концентрация n")
    steps = {
        scheme: ax.stairs(
            densities[scheme][index], FACES, baseline=None, lw=1.8, label=label, color=color
        )
        for scheme, (label, color) in SCHEMES.items()
    }
    (line,) = ax.plot([], [], color="#1a232b", lw=1.65, ls="--", label="Точное решение")
    update_exact(line, times[index])
    return steps, line


def update_exact(line, time):
    if time == 0:
        line.set_data(
            [0, PULSE_LEFT, PULSE_LEFT, PULSE_RIGHT, PULSE_RIGHT, LENGTH],
            BACKGROUND + AMPLITUDE * np.array([0, 0, 1, 1, 0, 0]),
        )
    else:
        line.set_data(X_PLOT, exact_density(X_PLOT, time))


def plot_summary(output, times, densities, errors):
    fig, ((early, zoom), (late, error)) = plt.subplots(2, 2, figsize=(11.6, 7.7))
    fig.subplots_adjust(left=0.082, right=0.975, top=0.81, bottom=0.08, wspace=0.25, hspace=0.47)
    fig.suptitle("Свободный перенос на периодическом отрезке", fontsize=17, y=0.98)
    front = int(np.argmin(np.abs(times - 0.11)))
    profile(early, times, densities, front)
    profile(zoom, times, densities, front)
    profile(late, times, densities, -1)
    early.set_title("t = 0,11")
    early.axvspan(0.55, 0.69, color="#516d7b", alpha=0.1, lw=0)
    zoom.set(xlim=(0.55, 0.69), title="Левый фронт при t = 0,11")
    late.set_title("t = 1,10")
    fig.legend(
        *early.get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.941),
        ncol=3,
        frameon=False,
        fontsize=12,
        handlelength=3,
    )

    setup_axes(error)
    for scheme, (_, color) in SCHEMES.items():
        error.plot(times, errors[scheme], lw=2.2, color=color)
    error.set(
        xlim=(0, times[-1]),
        ylim=(0, 0.03),
        xlabel="Время t",
        ylabel="Средняя абсолютная ошибка",
        title="Ошибка по всем ячейкам",
    )
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_errors(times, errors, output):
    """Plot the mean absolute error of the cell averages at every GIF frame."""
    ink = "#192e42"
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    fig.subplots_adjust(left=0.108, right=0.77, bottom=0.17, top=0.82)
    setup_axes(ax)
    ax.set(
        xlim=(0, times[-1]),
        ylim=(0, 0.030),
        xticks=np.linspace(0, 1.1, 12),
        yticks=np.arange(7) * 0.005,
    )
    ax.tick_params(labelsize=10, colors=ink, pad=6, length=3)
    ax.set_xlabel("Безразмерное время t", color=ink, fontsize=12, labelpad=7)
    ax.spines[["bottom", "left"]].set_color("#9aabb9")
    fig.text(
        0.043,
        0.906,
        "Средняя абсолютная ошибка концентрации",
        fontsize=16,
        color=ink,
        weight="bold",
    )
    for key, (label, color) in SCHEMES.items():
        values = errors[key]
        end = (times[-1], values[-1])
        ax.plot(times, values, color=color, lw=2.3)
        ax.plot(*end, marker="o", color=color, ms=5, clip_on=False)
        ax.annotate(
            label,
            end,
            xytext=(11, 3),
            textcoords="offset points",
            fontsize=11,
            color=color,
            va="bottom",
        )
        ax.annotate(
            f"{end[1]:.5f}".replace(".", ","),
            end,
            xytext=(11, -3),
            textcoords="offset points",
            fontsize=12,
            weight="bold",
            color=color,
            va="top",
        )
    fig.savefig(output, dpi=180)
    plt.close(fig)


def animate(output, times, densities, errors):
    ink = "#192e42"
    fig, ax = plt.subplots(figsize=(11, 5.9), dpi=100)
    fig.subplots_adjust(left=0.09, right=0.965, bottom=0.225, top=0.785)
    steps, line = profile(ax, times, densities, 0)
    steps["upwind"].set(label="1-й порядок · наветренная")
    steps["tvd"].set(label="2-й порядок · TVD minmod")
    for step in steps.values():
        step.set_linewidth(2.25)
    line.set(color="#141f2c", linewidth=1.9, dashes=(4, 3))
    ax.set_xticks(np.arange(11) / 10)
    ax.set_yticks([0.25, 0.5, 0.75, 1, 1.25])
    ax.tick_params(labelsize=11, colors=ink, pad=6, length=3)
    ax.set_xlabel("Координата x", fontsize=13, color=ink)
    ax.set_ylabel("Концентрация n", fontsize=13, color=ink, labelpad=10)
    ax.spines[["left", "bottom"]].set_color("#9aabb9")
    ax.legend(
        ncol=3,
        frameon=False,
        fontsize=12,
        handlelength=2.8,
        labelcolor=ink,
        bbox_to_anchor=(0.49, 1.025),
        loc="lower center",
    )
    fig.text(
        0.045,
        0.918,
        "Свободный перенос газа на периодическом отрезке",
        fontsize=19,
        color=ink,
        weight="bold",
    )
    clock = fig.text(0.963, 0.918, "", ha="right", fontsize=16, color=ink, family="monospace")
    fig.add_artist(plt.Line2D([0.045, 0.965], [0.104, 0.104], color="#ced8e1", lw=1))
    fig.text(0.045, 0.039, "Средняя абсолютная ошибка", fontsize=12, color=ink)
    values = {}
    for x, (key, (label, color)) in zip((0.405, 0.716), SCHEMES.items(), strict=True):
        fig.text(x, 0.039, label, fontsize=12, color=color)
        values[key] = fig.text(
            x + 0.14, 0.039, "", fontsize=13, color=color, family="monospace", weight="bold"
        )

    frames = []
    for i, t in enumerate(times):
        update_exact(line, t)
        clock.set_text(f"t = {t:.3f}".replace(".", ","))
        for key, step in steps.items():
            step.set_data(values=densities[key][i])
            values[key].set_text(f"{errors[key][i]:.5f}".replace(".", ","))
        fig.canvas.draw()
        rgb = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")
        frames.append(rgb.quantize(colors=192, dither=Image.Dither.NONE))
    plt.close(fig)
    durations = [round(9600 / (len(times) - 1))] * len(frames)
    durations[0], durations[-1] = 750, 1400
    frames[0].save(
        output, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=False
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/transport/pulse"))
    parser.add_argument("--frames", type=int, choices=(81, 241), default=241)
    parser.add_argument("--no-gif", action="store_true")
    args = parser.parse_args()

    times = np.linspace(0, 1.10, args.frames)
    densities, errors = compare(times)
    args.output.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        args.output / "errors.csv",
        np.column_stack((times, errors["upwind"], errors["tvd"])),
        delimiter=",",
        header="time,mae_upwind,mae_tvd",
        comments="",
        fmt="%.12g",
    )
    plot_summary(args.output / "upwind_vs_tvd.png", times, densities, errors)
    plot_errors(times, errors, args.output / "transport_errors.png")
    if not args.no_gif:
        animate(args.output / "transport_orders.gif", times, densities, errors)


if __name__ == "__main__":
    main()
