"""Plot the formation of a planar shock in a rarefied binary gas."""

import argparse
from pathlib import Path

import numpy as np

from gas_relaxation.solvers.shock_wave import ShockCheckpoint, shock_reservoirs, solve_shock_wave


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/transport/shock"))
    parser.add_argument("--duration", type=float, default=9.0)
    parser.add_argument("--cells", type=int, default=96)
    parser.add_argument("--samples", type=int, default=5_000)
    parser.add_argument(
        "--resume", type=Path, help="Advance from a saved checkpoint for the requested duration."
    )
    args = parser.parse_args()

    checkpoint = ShockCheckpoint.load(args.resume) if args.resume else None
    result = solve_shock_wave(
        cells=args.cells, duration=args.duration, samples=args.samples, checkpoint=checkpoint
    )
    args.output.mkdir(parents=True, exist_ok=True)
    result.checkpoint.save(args.output / "checkpoint.npz")
    print(f"Final step: {result.steps}")
    print(f"Local collision balance error: {result.collision_balance_error:.3e}")
    plot_history(result.x, result.history, result.checkpoint.mach, args.output)


def _front_position(x, density, level):
    crossings = np.flatnonzero((density[:-1] < level) & (density[1:] >= level))
    if not len(crossings):
        return np.nan
    i = crossings[0]
    return np.interp(level, density[i : i + 2], x[i : i + 2])


def plot_history(x, history, mach, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import PillowWriter

    initial, final = history[0], history[-1]
    left, right = (
        sum(state.species.concentration for state in side) for side in shock_reservoirs(mach)
    )
    levels = left + (right - left) * np.array([0.1, 0.5, 0.9])
    late_time = final.time - 0.15 * (final.time - initial.time)
    previous = min(history, key=lambda snapshot: abs(snapshot.time - late_time))
    for snapshot in (initial, previous, final):
        lower, center, upper = [
            _front_position(x, snapshot.density.sum(axis=1), level) for level in levels
        ]
        print(
            f"t={snapshot.time:.2f}: front center x={center:.4f}, 10–90% width={upper - lower:.4f}"
        )

    palette = (("#24678f", "Лёгкая компонента"), ("#ac542b", "Тяжёлая компонента"))
    initial_time = f"{initial.time:g}".replace(".", ",")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=100)
    fig.subplots_adjust(left=0.084, right=0.979, bottom=0.15, top=0.79, wspace=0.23)
    title = fig.suptitle("", y=0.95)
    curves = {}
    for ax, name, ylabel, panel in zip(
        axes,
        ("density", "temperature"),
        ("Концентрация", "Температура"),
        ("Концентрации компонент", "Температуры компонент"),
        strict=True,
    ):
        start = getattr(initial, name)
        limits = np.stack([getattr(snapshot, name) for snapshot in history])
        if initial.time == 0:
            step_x = (x[0], 0, 0, x[-1])
            ax.plot(
                step_x,
                (start[0, 0], start[0, 0], start[-1, 0], start[-1, 0]),
                "--",
                color="0.60",
                lw=1.2,
                label="Начальный скачок",
            )
        else:
            ax.plot(x, start, "--", color="0.55", lw=1.2)
            ax.plot([], [], "--", color="0.55", lw=1.2, label=f"Профили при t = {initial_time}")
        curves[name] = tuple(
            ax.plot(x, start[:, i], lw=1.8, color=color, label=label)[0]
            for i, (color, label) in enumerate(palette)
        )
        margin = 0.09 * np.ptp(limits)
        ax.set(
            xlabel=r"Координата $x$",
            ylabel=ylabel,
            title=panel,
            xlim=(x[0], x[-1]),
            ylim=(limits.min() - margin, limits.max() + margin),
        )
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
    axes[0].legend(loc="upper left", fontsize=8, frameon=False)

    def draw(snapshot):
        for name, lines in curves.items():
            for i, line in enumerate(lines):
                line.set_ydata(getattr(snapshot, name)[:, i])
        time = f"{snapshot.time:.2f}".replace(".", ",")
        title.set_text(f"Плоская ударная волна, M = {mach:g}, t = {time}")

    draw(final)
    fig.savefig(output / "profile.png", dpi=170)
    writer = PillowWriter(fps=10)
    with writer.saving(fig, output / "evolution.gif", dpi=100):
        draw(initial)
        for _ in range(8):
            writer.grab_frame()
        for snapshot in history[1:]:
            draw(snapshot)
            writer.grab_frame()
        for _ in range(12):
            writer.grab_frame()
    plt.close(fig)


if __name__ == "__main__":
    main()
