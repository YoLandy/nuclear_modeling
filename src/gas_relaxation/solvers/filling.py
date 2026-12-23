"""Run the open channel to a numerical plateau, with restart support."""

import csv
from pathlib import Path

import numpy as np

from ..grids.channel import build_channel_mesh
from ..postprocessing.equilibrium import ERRORS, RIGHT_DENSITY, converged, measure, plateau
from .channel import FreeMolecularTransport, SymmetricChannel

BALANCE_COLUMNS = (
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


def check_new_output(output: Path, *extra_files: str) -> None:
    """Keep incompatible channel archives separate, even after an interrupted run."""
    for name in ("restart.npz", "fields.npz", "balance.csv", *extra_files):
        path = output / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(
                f"{path} already exists. Choose a different --output directory. "
                "Use equilibrium --resume to continue a saved filling run."
            )


def write_balance(path: Path, rows: list[dict]) -> None:
    """Replace the full balance table atomically, including any restored prefix."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=BALANCE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def save_state(path: Path, state: SymmetricChannel, rows: list[dict]) -> None:
    """Commit the distribution and its diagnostics together after a successful write."""
    tmp = path.with_suffix(".tmp.npz")
    np.savez(
        tmp,
        g=state.g,
        dt=state.dt,
        right_density=state.right_density,
        resolution=state.solver.mesh.resolution,
        nodes=state.solver.grid.spec.shape[0],
        cutoff=state.solver.grid.spec.cutoff,
        history=[[r[k] for k in BALANCE_COLUMNS] for r in rows],
    )
    tmp.replace(path)


def _check_grid(data, state: SymmetricChannel) -> None:
    """The shape of g alone cannot distinguish different momentum grids."""
    if "nodes" not in data or "cutoff" not in data:
        raise ValueError("Cannot resume an archive without uniform momentum grid parameters.")
    spec = state.solver.grid.spec
    if data["nodes"] != spec.shape[0] or data["cutoff"] != spec.cutoff:
        raise ValueError("Momentum grid parameters do not match the saved run.")


def restore(path: Path, state: SymmetricChannel) -> list[dict]:
    """Load a compatible distribution and return its full diagnostic history."""
    with np.load(path) as data:
        if "history" not in data:
            raise ValueError("Cannot resume a filling run without checkpoint history.")
        _check_grid(data, state)
        if (
            data["dt"] != state.dt
            or data["right_density"] != state.right_density
            or data["resolution"] != state.solver.mesh.resolution
        ):
            raise ValueError("Checkpoint parameters do not match.")
        rows = [dict(zip(BALANCE_COLUMNS, x, strict=True)) for x in data["history"]]
        if not rows or any(row["t"] != t for t, row in enumerate(rows)):
            raise ValueError("Inconsistent checkpoint history.")
        for t, row in enumerate(rows):
            row.update(t=t, converged=int(row["converged"]))
        state.restore(data["g"])
        return rows


def _snapshot_time(t):
    return t <= 5 or t % 5 == 0


def _previous_samples(path, t, state: SymmetricChannel):
    # A stop between the two atomic writes can leave a longer fields archive.
    # Discard frames past the checkpoint and unscheduled final snapshots.
    with np.load(path) as data:
        _check_grid(data, state)
        if data["right_density"] != state.right_density or not np.array_equal(
            data["centers"], state.solver.mesh.centers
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


def _write_fields(path, samples, state: SymmetricChannel):
    mesh = state.solver.mesh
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
        nodes=state.solver.grid.spec.shape[0],
        cutoff=state.solver.grid.spec.cutoff,
        right_density=state.right_density,
    )
    tmp.replace(path)


def _done(rows, mean_only):
    if mean_only:
        return plateau([r["n_right"] for r in rows])
    return converged(rows)


def solve_filling(
    output: Path,
    nodes: int,
    limit: int,
    resume: bool = False,
    resolution: int = 16,
    right_density: float = RIGHT_DENSITY,
    mean_only: bool = False,
    cutoff: float = 5.0,
) -> None:
    """Advance in unit time intervals and save diagnostics, fields and restart data.

    The time limit is absolute, including when resuming. If the requested
    plateau is not reached by then, save the final step and raise RuntimeError.
    """
    if limit < 1 or not 0 <= right_density <= 1:
        raise ValueError("Expected a positive time limit and right density in [0, 1].")
    if not resume:
        check_new_output(output)
    checkpoint = output / "restart.npz"
    archive = output / "fields.npz"

    mesh = build_channel_mesh(resolution)
    solver = FreeMolecularTransport(mesh, nodes, cutoff=cutoff)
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
        samples = _previous_samples(archive, rows[-1]["t"], state)
        net = rows[-1]["net_in_AH"]
    else:
        output.mkdir(exist_ok=True, parents=True)
        # All three commands claim balance.csv exclusively before writing any results.
        (output / "balance.csv").touch(exist_ok=False)

    print(f"W/{resolution} steps/unit={steps} CFL={state.dt * solver.max_rate:.6f}")
    for t in range(len(rows), limit + 1):
        if t:
            net += state.advance(steps)
        f = state.fields()
        row = measure(
            t,
            mesh,
            f.density,
            f.velocity,
            f.temperature,
            net,
            right_density,
            equilibrium_temperature=solver.equilibrium_temperature,
        )
        rows.append(row)
        done = _done(rows, mean_only)
        row["converged"] = int(done)
        write_balance(output / "balance.csv", rows)
        final = done or t == limit
        if _snapshot_time(t) or final:
            samples.append((t, f.density, f.temperature, f.velocity))
        if final or t in (1, 5, 10) or (t > 0 and t % 20 == 0):
            _write_fields(archive, samples, state)
            save_state(checkpoint, state, rows)
        print(
            f"t={t} n_right={row['n_right']:.8f} max_speed={row['max_speed']:.4g} "
            f"balance={row['residual']:.2e}",
            flush=True,
        )
        if done:
            return
    raise RuntimeError("Stopped before reaching the plateau. Use --resume with a larger --limit.")
