"""Run the three-dimensional collisionless opening of the channel at t=0."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from gas_relaxation.grids.channel import build_channel_mesh
from gas_relaxation.grids.gmsh import write_msh
from gas_relaxation.solvers.channel import (
    ChannelBalance,
    FreeMolecularTransport,
    interval_count,
    solve_channel,
)
from gas_relaxation.solvers.filling import check_new_output

OUTPUT = Path("runs/channel")


def run(
    output: Path,
    nodes: int,
    resolution: int,
    interval: float,
    duration: float,
    right_density: float = 0.0,
    cutoff: float = 5.0,
    symmetric: bool = False,
):
    if right_density != 0 and output.resolve() == OUTPUT.resolve():
        raise ValueError("Choose a separate --output directory for a nonzero right density.")
    interval_count(duration, interval)
    check_new_output(output, "uniform.msh")
    start = perf_counter()
    mesh = build_channel_mesh(resolution)
    solver = FreeMolecularTransport(mesh, nodes, cutoff=cutoff)
    print(
        f"{len(mesh.cells)} cells, {len(solver.grid.points)} velocities, max dt {solver.dt_limit:.8f}"
    )

    def record(row: ChannelBalance) -> None:
        print(
            f"t={row.t:5.2f}  steps={row.steps:5d}  n_right={row.n_right_mean:.7f}  "
            f"balance={row.residual:.2e}  elapsed={perf_counter() - start:.1f}s",
            flush=True,
        )

    result = solve_channel(
        solver,
        duration=duration,
        interval=interval,
        right_density=right_density,
        on_sample=record,
        symmetric=symmetric,
    )

    output.mkdir(exist_ok=True, parents=True)
    with (output / "balance.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(ChannelBalance._fields)
        writer.writerows(result.balance)
    write_msh(mesh, output / "uniform.msh")
    np.savez_compressed(
        output / "fields.npz",
        times=result.times,
        centers=mesh.centers,
        volumes=mesh.volumes,
        zones=mesh.zones,
        resolution=resolution,
        nodes=nodes,
        cutoff=cutoff,
        dt=result.balance[1].dt,
        right_density=right_density,
        density=result.fields.density,
        velocity=result.fields.velocity,
        temperature=result.fields.temperature,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--nodes", type=int, default=16, help="Nodes per momentum axis")
    parser.add_argument("--cutoff", type=float, default=5.0, help="Momentum cutoff per axis")
    parser.add_argument("--resolution", type=int, default=16, help="Cells per channel width")
    parser.add_argument("--interval", type=float, default=0.05)
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument(
        "--right-density",
        type=float,
        default=0.0,
        help="Initial density at x/W > 0.5, T=1 (default: vacuum)",
    )
    parser.add_argument("--symmetric", action="store_true", help="Use y/z symmetry in storage")
    args = parser.parse_args()
    if args.right_density and args.output.resolve() == OUTPUT.resolve():
        parser.error("Specify a separate --output directory when using --right-density.")
    run(**vars(args))
