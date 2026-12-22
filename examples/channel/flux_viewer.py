"""Build a self-contained 3D viewer for the two half-range currents at FG."""

import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit

from gas_relaxation.postprocessing.streamlines import archive_grid, half_line, raster

from .fluxes import OUTPUT

# Sample the same points of FG for each half of velocity space.
SEEDS = [(y, z) for y in (0.36, 0.82) for z in (0.25, 0.78)]


def tank_grid(centers, volumes, current, r):
    # Currents already include density. Average by volume in a split cell.
    return raster(centers, volumes, np.ones_like(volumes), current, r)


@njit(cache=True)
def interpolate(field, x, y, z, incoming):
    """Trilinear interpolation from cell centres with an extra plane at FG."""
    r = field.shape[1]
    last = 4 * r - 1
    fx, fy, fz = (x + 1.5) * r - 0.5, y * r - 0.5, z * r - 0.5
    if fx >= last:
        # Half a grid interval between the last centre and the physical wall.
        fx = last + 2 * (fx - last)
    i, j, k = int(np.floor(fx)), int(np.floor(fy)), int(np.floor(fz))
    u = np.zeros(3)
    for a in range(i, i + 2):
        for b in range(j, j + 2):
            for c in range(k, k + 2):
                w = (1 - abs(fx - a)) * (1 - abs(fy - b)) * (1 - abs(fz - c))
                jj, kk = min(max(b, 0), r - 1), min(max(c, 0), r - 1)
                # The outgoing trace toward FG is upwind. The incoming
                # Maxwellian at the wall has zero mean transverse current.
                val = field[min(a, last + int(incoming)), jj, kk]
                u[0] += w * val[0]
                u[1] += w * val[1] * (-1 if b != jj else 1)
                u[2] += w * val[2] * (-1 if c != kk else 1)
    return u


@njit(cache=True)
def trace(field, y, z, incoming):
    """Use x as the independent variable since J_x has a fixed nonzero sign."""
    r = field.shape[1]
    # Stop at the centre of the first layer next to the membrane.
    steps = 12 * r - 4
    dx = -1 / (8 * r)
    points = np.empty((steps + 1, 4))
    count = 0
    for k in range(steps + 1):
        x = 2.5 + k * dx
        a = interpolate(field, x, y, z, incoming)
        if a[0] == 0:
            break  # no direction in a vacuum cell
        points[k] = x, y, z, np.sqrt(np.sum(a * a))
        count += 1
        if k == steps:
            break
        a /= a[0]
        b = interpolate(field, x + dx / 2, y + dx * a[1] / 2, z + dx * a[2] / 2, incoming)
        if b[0] == 0:
            break
        b /= b[0]
        c = interpolate(field, x + dx / 2, y + dx * b[1] / 2, z + dx * b[2] / 2, incoming)
        if c[0] == 0:
            break
        c /= c[0]
        d = interpolate(field, x + dx, y + dx * c[1], z + dx * c[2], incoming)
        if d[0] == 0:
            break
        d /= d[0]
        delta = dx / 6 * (a + 2 * b + 2 * c + d)
        y += delta[1]
        z += delta[2]
        if not (0 <= y <= 1 and 0 <= z <= 1):
            raise ValueError("Current line left the symmetry sector")
    valid = points[:count]
    return valid[::4] if incoming else valid[::-4]


def trace_group(grid, incoming=False):
    lines = []
    for y, z in SEEDS:
        p = trace(grid, y, z, incoming)
        if len(p) < 2:
            continue
        p[:, :3] = np.round(p[:, :3], 6)
        p[:, 3] = np.round(p[:, 3], 10)
        lines.append(p.tolist())
    return lines


def net_group(total):
    """The total current need not be monotone in x, so use arc length."""
    lines = []
    for seed in (
        (1.04, 0.12, 0.12),
        (1.04, 0.3, 0.1),
        (1.04, 0.1, 0.3),
        (1.32, 0.79, 0.79),
        (1.15, 0.85, 0.55),
    ):
        p = np.array(seed)
        step = 1 / (8 * total.shape[1])
        a, b = (half_line(total, p, ds) for ds in (-step, step))
        line = np.concatenate((a[:0:-1], b))
        if len(line) < 2:
            continue
        # Stop at the opening on the right side. An interior point may
        # have originated in the channel when traced in reverse.
        line = line[line[:, 0] >= 1.0]
        if len(line) < 2:
            continue
        chosen = np.unique(np.r_[np.arange(0, len(line), 3), len(line) - 1])
        p = line[chosen][:, [0, 1, 2, 4, 3]]
        p[:, 4] = np.sign(p[:, 4])
        lines.append(np.round(p, 9).tolist())
    return lines


def frames(data):
    resolution = int(data["resolution"])
    centers, volumes = data["centers"], data["volumes"]
    areas, owners = data["fg_areas"], data["fg_cells"]
    corner = np.argmin(np.linalg.norm(centers - [1.0, 1.0, 1.0], axis=1))
    for t, jp, jm, wall_p, wall_m in zip(
        data["times"],
        data["forward"],
        data["backward"],
        data["fg_toward"],
        data["fg_away"],
        strict=True,
    ):
        if not (
            np.allclose(wall_p, jp[owners, 0], rtol=1e-12, atol=2e-13)
            and np.allclose(wall_m, wall_p, rtol=1e-12, atol=2e-13)
        ):
            raise ValueError(f"Inconsistent FG wall fluxes at t={t}.")
        gp = tank_grid(centers, volumes, jp, resolution)
        gm = tank_grid(centers, volumes, jm, resolution)
        # The incoming diffuse trace at the wall is purely normal.
        fg = np.zeros_like(gp[-1:])
        fg[0, :, :, 0] = -gp[-1, :, :, 0]
        gm_fg = np.concatenate((gm, fg))
        yield {
            "t": float(t),
            "plus": trace_group(gp),
            "minus": trace_group(gm_fg, True),
            "net": net_group(gp + gm) if t else [],
            "wall": [np.average(a, weights=areas) for a in (wall_p, -wall_m)],
            "corner": [jp[corner, 0], jm[corner, 0]],
        }


def write_viewer(source: Path, output: Path) -> None:
    if output.resolve() == source.resolve():
        raise ValueError("Choose an output path different from the input archive.")
    with np.load(source) as data:
        resolution = int(data["resolution"])
        nodes, _ = archive_grid(data)
        series = list(frames(data))
    if not series:
        raise ValueError("No flux frames to display.")
    payload = json.dumps(series, separators=(",", ":"), allow_nan=False)
    template = Path(__file__).with_name("particle_flux_3d.html").read_text(encoding="utf-8")
    page = template.replace("__FRAMES__", payload)
    page = page.replace("__RESOLUTION__", str(resolution)).replace("__NODES__", str(nodes))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(page, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=OUTPUT / "fields.npz")
    parser.add_argument(
        "--output", type=Path, help="Default: flux_3d.html beside the source archive"
    )
    args = parser.parse_args()
    output = args.output or args.source.with_name("flux_3d.html")
    write_viewer(args.source, output)
    print(output)
