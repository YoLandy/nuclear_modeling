"""Run the open channel to a numerical plateau, with restart support."""

import argparse
import csv
from pathlib import Path

import numpy as np

from gas_relaxation.channel.equilibrium import ERRORS, RIGHT_DENSITY, converged, measure, plateau
from gas_relaxation.channel.mesh import build_channel_mesh
from gas_relaxation.channel.symmetric import SymmetricChannel
from gas_relaxation.channel.transport import FreeMolecularTransport, maxwell_rule

KEYS = (
    "t",
    "particles",
    "net_in_AH",
    "residual",
    "n_left",
    "n_channel",
    "n_right",
    *ERRORS,
    "n_corner",
    "ux_corner",
    "pressure_corner",
    "converged",
)


def table(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=KEYS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def save_state(path, state, rows):
    """Commit the distribution and its diagnostics together after a successful write."""
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        g=state.g,
        dt=state.dt,
        right_density=state.right_density,
        resolution=state.solver.mesh.resolution,
        history=[[r[k] for k in KEYS] for r in rows],
    )
    tmp.replace(path)


def restore(path, state):
    with np.load(path) as data:
        if (
            data["dt"] != state.dt
            or data["right_density"] != state.right_density
            or data["resolution"] != state.solver.mesh.resolution
        ):
            raise ValueError("Checkpoint parameters do not match.")
        rows = [dict(zip(KEYS, x, strict=True)) for x in data["history"]]
        if not rows or any(row["t"] != t for t, row in enumerate(rows)):
            raise ValueError("Inconsistent checkpoint history.")
        for t, row in enumerate(rows):
            row.update(t=t, converged=int(row["converged"]))
        state.restore(data["g"])
        return rows


def _snapshot_time(t):
    return t <= 5 or t % 5 == 0


def _previous_samples(path, t, mesh, order, right_density):
    # A stop between the two atomic writes can leave a longer fields archive.
    # Discard frames past the checkpoint and unscheduled final snapshots.
    with np.load(path) as data:
        if (
            data["velocity_order"] != order
            or data["right_density"] != right_density
            or not np.array_equal(data["centers"], mesh.centers)
        ):
            raise ValueError("Fields archive and checkpoint parameters disagree.")
        times = data["times"]
        expected = [i for i in range(t + 1) if _snapshot_time(i)]
        if not np.array_equal(times[: len(expected)], expected):
            raise ValueError("Fields archive is missing saved times.")
        return list(
            zip(
                expected,
                data["density"][: len(expected)],
                data["temperature"][: len(expected)],
                data["velocity"][: len(expected)],
                strict=True,
            )
        )


def _write_fields(path, samples, mesh, order, right_density):
    tmp = path.with_suffix(".tmp.npz")
    times, density, temperature, velocity = zip(*samples)
    np.savez_compressed(
        tmp,
        times=times,
        density=density,
        temperature=temperature,
        velocity=velocity,
        centers=mesh.centers,
        volumes=mesh.volumes,
        zones=mesh.zones,
        resolution=mesh.resolution,
        velocity_order=order,
        right_density=right_density,
    )
    tmp.replace(path)


def _done(rows, mean_only):
    if mean_only:
        return plateau([r["n_right"] for r in rows])
    return converged(rows)


def run(
    output: Path,
    order: int,
    limit: int,
    resume=False,
    resolution=16,
    right_density=RIGHT_DENSITY,
    mean_only=False,
):
    if limit < 1 or not 0 <= right_density <= 1:
        raise ValueError("Expected a positive time limit and right density in [0, 1].")
    output.mkdir(exist_ok=True, parents=True)
    checkpoint = output / "restart.npz"
    archive = output / "fields.npz"
    if checkpoint.exists() and not resume:
        raise FileExistsError("Use --resume or choose another output directory.")

    mesh = build_channel_mesh(resolution)
    solver = FreeMolecularTransport(mesh, maxwell_rule(order))
    state = SymmetricChannel(solver, solver.time_step(), right_density=right_density)
    steps = round(1 / state.dt)
    rows, samples, net = [], [], 0.0
    if resume:
        rows = restore(checkpoint, state)
        if _done(rows, mean_only):
            print(f"Already converged at t={rows[-1]['t']}.")
            return
        if limit <= rows[-1]["t"]:
            raise ValueError("The time limit must exceed the checkpoint time.")
        samples = _previous_samples(archive, rows[-1]["t"], mesh, order, right_density)
        net = rows[-1]["net_in_AH"]

    print(f"W/{resolution} steps/unit={steps} CFL={state.dt * solver.max_rate:.6f}")
    for t in range(len(rows), limit + 1):
        if t:
            net += state.advance(steps)
        f = state.fields()
        row = measure(t, mesh, f.density, f.velocity, f.temperature, net, right_density)
        rows.append(row)
        done = _done(rows, mean_only)
        row["converged"] = int(done)
        table(output / "balance.csv", rows)
        if _snapshot_time(t) or done or t == limit:
            samples.append((t, f.density, f.temperature, f.velocity))
        if t in (1, 5, 10) or (t and t % 20 == 0) or done or t == limit:
            _write_fields(archive, samples, mesh, order, right_density)
            save_state(checkpoint, state, rows)
        print(
            f"t={t} n_right={row['n_right']:.8f} max_speed={row['max_speed']:.4g} "
            f"balance={row['residual']:.2e}",
            flush=True,
        )
        if done:
            return
    raise RuntimeError("Stopped before reaching the plateau. Use --resume with a larger --limit.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/channel/equilibrium"))
    parser.add_argument("--order", type=int, default=8)
    parser.add_argument("--resolution", type=int, default=16)
    parser.add_argument("--limit", type=int, default=450)
    parser.add_argument("--right-density", type=float, default=RIGHT_DENSITY)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--mean-only", action="store_true", help="Stop based on the downstream mean density alone."
    )
    run(**vars(parser.parse_args()))
