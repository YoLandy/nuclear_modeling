"""Measure the particle balance on all six faces of the DE and FG corner cells."""

import argparse
from pathlib import Path

import numpy as np

from gas_relaxation.grids.channel import FaceTag
from gas_relaxation.postprocessing.balance import FACES, NAMES, sample, setup

OUTPUT = Path("runs/channel/balance")


def run(
    output: Path = OUTPUT, *, nodes=16, cutoff=5.0, resolution=16, right_density=1e-7, duration=10.0
):
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("Expected a positive finite duration.")
    solver, state, cells, faces = setup(
        nodes, cutoff=cutoff, resolution=resolution, right_density=right_density
    )
    steps = round(duration / state.dt)
    if not steps or not np.isclose(steps * state.dt, duration, atol=1e-12, rtol=0):
        raise ValueError("Choose a duration divisible by the step, e.g. a multiple of 0.05.")
    area = np.array([[face.area for face in group] for group in faces])
    tags = np.array([[face.tag for face in group] for group in faces])
    volume = solver.mesh.volumes[cells]
    times = np.arange(steps + 1) * state.dt
    before, after = np.empty((2, len(times), len(cells)))
    current = np.empty((len(times), len(cells), len(FACES), 2))
    # Each sample records the old-time traces and takes one real solver step.
    for k, time in enumerate(times):
        before[k], after[k], current[k] = sample(solver, state, cells, faces)
        if k % max(1, steps // 10) == 0:
            print(f"t={time:.4f}  n_DE={before[k, 0]:.8f}  n_FG={before[k, 1]:.8f}", flush=True)

    rates = (current[..., 0] - current[..., 1]) * area / volume[:, None]
    residual = after - before - state.dt * rates.sum(axis=-1)
    scale = max(1.0, right_density)
    if not np.isfinite(current).all() or current.min() < 0:
        raise ArithmeticError("Invalid one-way flux.")
    if not np.allclose(residual, 0, atol=2e-14 * scale):
        raise ArithmeticError("The face fluxes do not account for the density change.")
    if not np.allclose(rates[:, tags != FaceTag.INTERIOR], 0, atol=2e-14 * scale * resolution / 16):
        raise ArithmeticError("Nonzero net flux through an impermeable boundary.")
    if not np.array_equal(before[1:], after[:-1]):
        raise ArithmeticError("Inconsistent consecutive steps.")
    output.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        output / "balance.npz",
        times=times,
        dt=state.dt,
        cells=cells,
        resolution=resolution,
        nodes=nodes,
        cutoff=cutoff,
        right_density=right_density,
        corners=NAMES,
        faces=FACES,
        centers=solver.mesh.centers[cells],
        volume=volume,
        area=area,
        tags=tags,
        before=before,
        after=after,
        current=current,
        rates=rates,
        residual=residual,
    )
    print(f"Maximum one-step number balance error: {abs(residual).max():.2e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--nodes", type=int, default=16, help="Nodes per momentum axis")
    parser.add_argument("--cutoff", type=float, default=5.0, help="Momentum cutoff per axis")
    parser.add_argument("--resolution", type=int, default=16, help="Cells per channel width")
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--right-density", type=float, default=1e-7)
    run(**vars(parser.parse_args()))
