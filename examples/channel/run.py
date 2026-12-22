"""Run the three-dimensional collisionless opening of the channel at t=0."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from gas_relaxation.channel.mesh import CHANNEL, DOWNSTREAM, UPSTREAM, build_channel_mesh
from gas_relaxation.channel.transport import FreeMolecularTransport, maxwell_rule, moments

OUTPUT = Path("runs/channel")


def run(
    output: Path,
    order: int,
    resolution: int,
    interval: float,
    duration: float,
    right_density: float = 0.0,
):
    if right_density != 0 and output.resolve() == OUTPUT.resolve():
        raise ValueError("Choose a separate --output directory for a nonzero right density.")
    if not (np.isfinite(interval) and interval > 0 and np.isfinite(duration)):
        raise ValueError("A finite duration and positive output interval are required.")
    count = round(duration / interval)
    if count < 1 or not np.isclose(count * interval, duration, atol=1e-12, rtol=0):
        raise ValueError("Duration must be a positive multiple of the output interval.")
    start = perf_counter()
    mesh = build_channel_mesh(resolution)
    rule = maxwell_rule(order)
    solver = FreeMolecularTransport(mesh, rule)
    g = solver.initial(right_density)
    output.mkdir(exist_ok=True, parents=True)
    mesh.write_msh(output / "uniform.msh")
    times = np.arange(count + 1) * interval
    density = np.empty((len(times), len(g)))
    velocity = np.empty((*density.shape, 3))
    temperature = np.empty_like(density)
    # For the initial Maxwellians each column of g is the density.
    initial_number = float(mesh.volumes @ g[:, 0])
    g_min, g_max = sorted((1.0, right_density))
    tolerance = 1e-11 * g_max
    regions = [mesh.zones == z for z in (UPSTREAM, CHANNEL, DOWNSTREAM)]
    number_in = 0.0
    steps = 0
    print(f"{len(g)} cells, {g.shape[1]} velocities, max dt {solver.dt_limit:.8f}")
    with (output / "balance.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "t",
                "steps",
                "dt",
                "max_cfl",
                "particles",
                "net_in_AH",
                "residual",
                "n_left_mean",
                "n_channel_mean",
                "n_right_mean",
                "min_g",
                "max_g",
            ]
        )
        dt = 0.0
        for j, t in enumerate(times):
            if j:
                nsteps, added = solver.advance(g, interval)
                dt = interval / nsteps
                steps += nsteps
                number_in += added
            fields = moments(g, rule)
            density[j], velocity[j], temperature[j] = (
                fields.density,
                fields.velocity,
                fields.temperature,
            )
            total = float(mesh.volumes @ fields.density)
            residual = total - initial_number - number_in
            means = [float(np.average(fields.density[r], weights=mesh.volumes[r])) for r in regions]
            low, high = float(g.min()), float(g.max())
            if not (
                max(0.0, g_min - tolerance) <= low <= high <= g_max + tolerance
                and abs(residual) < 1e-10 * g_max
            ):
                raise ArithmeticError(f"t={t}: min={low}, max={high}, balance={residual}")
            filled = fields.density > 0
            if not (
                np.isfinite(fields.velocity[filled]).all()
                and np.isfinite(fields.temperature[filled]).all()
                and np.all(fields.temperature[filled] >= -1e-12)
            ):
                raise ArithmeticError(f"Invalid moments at t={t}")
            writer.writerow(
                [t, steps, dt, dt * solver.max_rate, total, number_in, residual, *means, low, high]
            )
            stream.flush()
            if j % max(1, count // 8) == 0 or j == count:
                print(
                    f"t={t:5.2f}  steps={steps:5d}  n_right={means[-1]:.7f}  "
                    f"balance={residual:.2e}  elapsed={perf_counter() - start:.1f}s",
                    flush=True,
                )
    np.savez_compressed(
        output / "fields.npz",
        times=times,
        centers=mesh.centers,
        volumes=mesh.volumes,
        zones=mesh.zones,
        resolution=resolution,
        velocity_order=order,
        right_density=right_density,
        density=density,
        velocity=velocity,
        temperature=temperature,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--order", type=int, default=8, help="Nodes per velocity half-axis")
    parser.add_argument("--resolution", type=int, default=16, help="Cells per channel width")
    parser.add_argument("--interval", type=float, default=0.05)
    parser.add_argument("--duration", type=float, default=4.0)
    parser.add_argument(
        "--right-density",
        type=float,
        default=0.0,
        help="Initial density at x/W > 0.5, T=1 (default: vacuum)",
    )
    args = parser.parse_args()
    if args.right_density and args.output.resolve() == OUTPUT.resolve():
        parser.error("Specify a separate --output directory when using --right-density.")
    run(**vars(args))
