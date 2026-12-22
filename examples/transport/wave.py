"""Compare a periodic free-streaming wave against exact trajectories."""

import argparse
from math import pi
from pathlib import Path

import matplotlib
import numpy as np

from gas_relaxation import GridSpec, Species, solve_periodic_transport
from gas_relaxation.model import Distribution


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/transport/wave"))
    parser.add_argument("--scheme", choices=("upwind", "tvd"), default="tvd")
    args = parser.parse_args()

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gas = Species(1.5, 1.0, 0.9, 0.65, GridSpec((16, 6, 6), 6.0))
    thermal = Distribution.maxwellian(gas)
    vx = thermal.grid.points[:, 0] / gas.mass
    weights = thermal.values * thermal.grid.cell_volume
    length, amplitude = 2 * pi, 0.3
    times = (0, 0.8, 1.6)
    resolutions = (32, 64, 128)
    errors = []
    upwind_errors = []

    def distribution_error(result, exact):
        difference = np.abs(result.final_distribution - exact)
        return float(difference.sum(axis=1).mean() * thermal.grid.cell_volume)

    for cells in resolutions:
        dx = length / cells
        x = (np.arange(cells) + 0.5) * dx
        averaged_amplitude = amplitude * np.sinc(dx / (2 * pi))
        initial_density = 1 + averaged_amplitude * np.cos(x)
        result = solve_periodic_transport(
            gas, initial_density, length=length, times=times, scheme=args.scheme
        )
        exact_distribution = (
            1 + averaged_amplitude * np.cos(x[:, None] - times[-1] * vx)
        ) * thermal.values
        errors.append(distribution_error(result, exact_distribution))
        if args.scheme == "tvd":
            upwind = solve_periodic_transport(gas, initial_density, length=length, times=times)
            upwind_errors.append(distribution_error(upwind, exact_distribution))

    # Draw profiles on the finest grid only.
    exact = np.array(
        [1 + averaged_amplitude * np.cos(x[:, None] - time * vx) @ weights for time in times]
    )
    numerical = np.stack([snapshot.density for snapshot in result.snapshots])
    fig, (profiles, error_plot) = plt.subplots(1, 2, figsize=(10.5, 3.9), layout="constrained")
    profiles.plot(result.x, numerical[0], color="0.55", label="Начальная плотность")
    for i, color in ((1, "#397a91"), (2, "#b2602b")):
        profiles.plot(result.x, numerical[i], color=color, label=f"Расчёт, t = {times[i]:g}")
        profiles.plot(result.x, exact[i], color=color, ls="--")
    profiles.plot([], [], color="0.35", ls="--", label="Точное решение")
    name = "TVD с minmod" if args.scheme == "tvd" else "Наветренная схема"
    profiles.set(xlabel="Координата x", ylabel="Плотность", title=f"Свободный перенос, {name}")
    profiles.legend(frameon=False, fontsize=8)

    dx_values = length / np.asarray(resolutions)
    error_plot.loglog(dx_values, errors, "o-", color="#397a91", label=name)
    if args.scheme == "tvd":
        error_plot.loglog(
            dx_values, upwind_errors, "s-", color="#b2602b", label="Наветренная схема"
        )
        error_plot.loglog(
            dx_values,
            errors[0] * (dx_values / dx_values[0]) ** 2,
            "--",
            color="0.5",
            label=r"Второй порядок, $\propto \Delta x^2$",
        )
    else:
        error_plot.loglog(
            dx_values,
            dx_values * errors[0] / dx_values[0],
            "--",
            color="0.5",
            label=r"Первый порядок, $\propto \Delta x$",
        )
    error_plot.set(
        xlabel=r"Шаг сетки $\Delta x$",
        ylabel=r"Ошибка распределения $L^1$",
        title="Сгущение сетки, t = 1,6",
    )
    error_plot.legend(frameon=False, fontsize=8)
    for ax in (profiles, error_plot):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.22)

    args.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output / "density.png", dpi=170)
    plt.close(fig)
    np.savetxt(
        args.output / "density.csv",
        np.column_stack(
            (
                np.tile(result.x, len(times)),
                np.repeat(times, len(result.x)),
                numerical.ravel(),
                exact.ravel(),
            )
        ),
        delimiter=",",
        header="x,time,numerical_density,exact_density",
        comments="",
    )
    if args.scheme == "tvd":
        np.savetxt(
            args.output / "convergence.csv",
            np.column_stack((resolutions, errors, upwind_errors)),
            delimiter=",",
            header="cells,tvd_error,upwind_error",
            comments="",
        )
    for cells, error in zip(resolutions, errors):
        print(f"{cells:3d} cells: L1 distribution error = {error:.5e}")
    initial = result.snapshots[0]
    for title, key in (
        ("particle number", "particle_number"),
        ("energy", "energy"),
        ("momentum", "momentum"),
    ):
        reference = np.asarray(getattr(initial, key))
        drift = max(
            float(np.max(np.abs(np.asarray(getattr(s, key)) - reference))) for s in result.snapshots
        )
        print(f"Maximum {title} drift: {drift:.3e}")


if __name__ == "__main__":
    main()
