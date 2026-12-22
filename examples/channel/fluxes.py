"""Split particle currents by the sign of the axial velocity and verify the FG wall flux."""

import argparse
import csv
from pathlib import Path

import numpy as np

from gas_relaxation.grids.channel import END_WALL, build_channel_mesh
from gas_relaxation.postprocessing.fluxes import currents, fg_flux
from gas_relaxation.solvers.channel import FreeMolecularTransport, SymmetricChannel

OUTPUT = Path("runs/channel/fluxes")


def run(
    output: Path = OUTPUT,
    *,
    nodes=16,
    cutoff=5.0,
    resolution=16,
    right_density=1e-7,
    duration=10.0,
    interval=0.25,
):
    if not (np.isfinite(duration) and np.isfinite(interval) and interval > 0):
        raise ValueError("Expected a finite duration and positive output interval.")
    count = round(duration / interval)
    if count < 1 or not np.isclose(count * interval, duration, rtol=0, atol=1e-12):
        raise ValueError("Duration must be a positive multiple of the output interval.")
    mesh = build_channel_mesh(resolution)
    solver = FreeMolecularTransport(mesh, nodes, cutoff=cutoff)
    # Preserve the same step as the main run for intervals divisible by 0.05.
    dt = solver.time_step()
    if not np.isclose(round(interval / dt) * dt, interval, rtol=1e-12, atol=0):
        dt = solver.time_step(interval)
    steps = round(interval / dt)
    state = SymmetricChannel(solver, dt, right_density=right_density)
    owners = mesh.owner[mesh.tags == END_WALL]
    areas = mesh.area_vectors[mesh.tags == END_WALL, 0]
    corner = np.argmin(np.linalg.norm(mesh.centers - [1.0, 1.0, 1.0], axis=1))
    times = np.arange(count + 1) * interval
    forward = np.empty((len(times), len(mesh.cells), 3))
    backward = np.empty_like(forward)
    toward = np.empty((len(times), len(owners)))
    away = np.empty_like(toward)
    momentum_weights = solver.weights[:, None] * solver.grid.points
    output.mkdir(exist_ok=True, parents=True)
    with (output / "balance.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "t",
                "fg_mean_toward",
                "fg_mean_away",
                "fg_max_imbalance",
                "max_current_error",
                "corner_jplus_x",
                "corner_jminus_x",
                "corner_net_x",
            )
        )
        for k, t in enumerate(times):
            if k:
                state.advance(steps)
            positive, negative = currents(state.g, solver)
            forward[k] = state.expand_vectors(positive)
            backward[k] = state.expand_vectors(negative)
            toward[k], away[k] = fg_flux(solver, state.g[state.mapping[owners]])
            # Compute the unsplit first moment directly, also valid in vacuum.
            total = state.expand_vectors(state.g @ momentum_weights)
            residual = np.max(np.abs(toward[k] - away[k]))
            err = np.max(np.abs(forward[k] + backward[k] - total))
            scale = max(1.0, right_density)
            if not (
                forward[k, :, 0].min() >= 0
                and backward[k, :, 0].max() <= 0
                and np.allclose(forward[k, owners, 0], toward[k], rtol=0, atol=2e-13 * scale)
                and residual < 1e-12 * scale
                and err < 2e-12 * scale
            ):
                raise ArithmeticError(f"t={t}, wall={residual}, split={err}")
            plus, minus = forward[k, corner, 0], backward[k, corner, 0]
            means = [np.average(v, weights=areas) for v in (toward[k], away[k])]
            writer.writerow([t, *means, residual, err, plus, minus, plus + minus])
            stream.flush()
            print(f"t={t:g} FG={means[0]:.8f} imbalance={residual:.2e} split={err:.2e}", flush=True)
    np.savez_compressed(
        output / "fields.npz",
        times=times,
        centers=mesh.centers,
        zones=mesh.zones,
        volumes=mesh.volumes,
        resolution=resolution,
        nodes=nodes,
        cutoff=cutoff,
        dt=dt,
        right_density=right_density,
        forward=forward,
        backward=backward,
        fg_cells=owners,
        fg_areas=areas,
        fg_toward=toward,
        fg_away=away,
    )
    np.savez(
        output / "restart.npz",
        t=times[-1],
        dt=dt,
        resolution=resolution,
        nodes=nodes,
        cutoff=cutoff,
        right_density=right_density,
        g=state.g,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--nodes", type=int, default=16, help="Nodes per momentum axis")
    parser.add_argument("--cutoff", type=float, default=5.0, help="Momentum cutoff per axis")
    parser.add_argument("--resolution", type=int, default=16, help="Cells per channel width")
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--interval", type=float, default=0.25)
    parser.add_argument("--right-density", type=float, default=1e-7)
    run(**vars(parser.parse_args()))
