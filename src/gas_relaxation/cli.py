"""Run the reference experiment and save its results in a fresh directory."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .model import SimulationConfig
from .postprocessing.plotting import plot_history
from .solvers.homogeneous import SimulationResult, simulate


def write_outputs(directory: Path, config: SimulationConfig, result: SimulationResult) -> None:
    with (directory / "moments.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            (
                "step",
                "time",
                "nA",
                "nB",
                "pAx",
                "pAy",
                "pAz",
                "pBx",
                "pBy",
                "pBz",
                "EA",
                "EB",
                "E_total",
                "HA",
                "HB",
                "Htotal",
                "total_updates",
                "updates_aa",
                "updates_bb",
                "updates_ab",
            )
        )
        for row in result.history:
            writer.writerow(
                (
                    row.step,
                    row.time,
                    row.a.concentration,
                    row.b.concentration,
                    *row.a.momentum,
                    *row.b.momentum,
                    row.a.energy,
                    row.b.energy,
                    row.total_energy,
                    row.a.h,
                    row.b.h,
                    row.total_h,
                    row.total_updates,
                    row.updates_aa,
                    row.updates_bb,
                    row.updates_ab,
                )
            )

    (directory / "config.json").write_text(
        json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8"
    )
    a, b = result.a, result.b
    np.savez_compressed(
        directory / "distributions.npz",
        f_a=a.values.reshape(a.grid.spec.shape),
        f_b=b.values.reshape(b.grid.spec.shape),
        p_a=a.grid.points.reshape(*a.grid.spec.shape, 3),
        p_b=b.grid.points.reshape(*b.grid.spec.shape, 3),
    )
    figure = plot_history(result.history)
    figure.savefig(directory / "history.png", dpi=150)

    import matplotlib.pyplot as plt

    plt.close(figure)


def main() -> None:
    defaults = SimulationConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=defaults.steps)
    parser.add_argument("--samples", type=int, default=defaults.samples)
    parser.add_argument("--dt", type=float, default=defaults.dt)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--record-every", type=int, default=defaults.record_every)
    parser.add_argument(
        "--self-collisions", action="store_true", help="Include A–A and B–B collision steps."
    )
    parser.add_argument("--output", type=Path, default=Path("runs/relaxation"))
    args = parser.parse_args()
    try:
        config = SimulationConfig(
            steps=args.steps,
            samples=args.samples,
            dt=args.dt,
            seed=args.seed,
            record_every=args.record_every,
            include_self_collisions=args.self_collisions,
        )
    except ValueError as error:
        parser.error(str(error))
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    import matplotlib

    matplotlib.use("Agg")
    result = simulate(config)
    try:
        args.output.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"Output already exists: {args.output}")
    write_outputs(args.output, config, result)
    start, end = result.history[0], result.history[-1]
    print(f"Steps: {end.step}; applied collision updates: {end.total_updates:,}")
    if config.include_self_collisions:
        print(f"A–A: {end.updates_aa:,}, B–B: {end.updates_bb:,}, A–B: {end.updates_ab:,}")
    print(f"Total energy change: {end.total_energy - start.total_energy:+.3e}")
    print(f"Total H change: {end.total_h - start.total_h:+.6g}")
    print(f"Output: {args.output}")


if __name__ == "__main__":
    main()
