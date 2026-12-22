"""Trace instantaneous streamlines on the finite-volume channel mesh.

The solver stores one cell average per prism. Only this plotting module
reconstructs a continuous vector field and integrates along its direction.
"""

import numpy as np
from numba import njit

SPEED_FLOOR = 1e-11

# One quadrant suffices. The renderer reflects each nonzero coordinate independently.
SEEDS = (
    (0.5, 0.0, 0.0),
    (0.5, 0.255, 0.0),
    (0.5, 0.0, 0.255),
    (0.5, 0.225, 0.225),
    (-0.26, 0.78, 0.78),
    (1.43, 0.80, 0.80),
    (1.25, 0.78, 0.78),
    (1.09, 0.79, 0.79),
    (1.15, 0.855, 0.54),
    (1.15, 0.54, 0.855),
)


def _cell_velocity(n, velocity):
    """The velocity moment is undefined in vacuum. Its momentum is still zero."""
    if not np.isfinite(n).all() or np.any(n < 0):
        raise ValueError("Density must be finite and nonnegative.")
    if np.any(n == 0):
        velocity = np.where(n[:, None] > 0, velocity, 0.0)
    if not np.isfinite(velocity).all():
        raise ValueError("Non-finite velocity in an occupied cell.")
    return velocity


def raster(centers, volumes, n, velocity, r):
    """Conserve number and momentum when combining split prisms for interpolation."""
    return _project(centers, volumes * n, _cell_velocity(n, velocity), r)


def _project(centers, mass, velocity, r):
    indices = np.floor((centers + [1.5, 0, 0]) * r).astype(int)
    shape = (4 * r, r, r)
    flat = np.ravel_multi_index(indices.T, shape)
    weight = np.bincount(flat, weights=mass, minlength=np.prod(shape))
    grid = np.full((len(weight), 3), np.nan)
    for k in range(3):
        p = np.bincount(flat, weights=mass * velocity[:, k], minlength=len(weight))
        np.divide(p, weight, out=grid[:, k], where=weight > 0)
    return grid.reshape(*shape, 3)


@njit(cache=True)
def inside(p):
    x, y, z = p
    if not (-1.5 <= x <= 2.5 and 0 <= y <= 1 and 0 <= z <= 1):
        return False
    return x <= 0 or x >= 1 or (y <= 0.5 and z <= 0.5 and y + z <= 11 / 16)


@njit(cache=True)
def wall_trace(a, x, y, z, r):
    """Reconstruct the velocity at impermeable faces for plotting only.

    Connect the first cell centre to zero normal velocity at the wall.
    Tangential components can slip. At the lip, fade the correction
    continuously over half a cell into the opening and the reservoir.
    """
    h = 0.5 / r
    # FG. AH at x=-1.5 is open.
    a[0] *= min(1.0, (2.5 - x) / h)
    dy, dz = 0.5 - y, 0.5 - z
    diagonal = (11 / 16 - y - z) / np.sqrt(2.0)
    gap = min(dy, dz, diagonal)
    # BC and DE. Within the aperture the nearest solid is the rim.
    end = min(abs(x), abs(x - 1.0))
    if end < h:
        a[0] *= min(1.0, np.hypot(end, max(0.0, gap)) / h)

    # CD. The two flat sides and the bevel can meet at either vertex.
    # Distribute the diagonal correction only over unconstrained components.
    distance = max(0.0, -x, x - 1.0, -gap)
    if distance < h and gap < h:
        wy = min(1.0, max(0.0, dy / h))
        wz = min(1.0, max(0.0, dz / h))
        wd = min(1.0, max(0.0, diagonal / h))
        uy, uz = wy * a[1], wz * a[2]
        correction = (1.0 - wd) * (uy + uz) / (wy + wz)
        blend = 1.0 - distance / h
        a[1] += blend * (uy - wy * correction - a[1])
        a[2] += blend * (uz - wz * correction - a[2])


@njit(cache=True)
def evaluate(grid, p):
    """Interpolate cell means with specular symmetry and impermeable walls."""
    r = grid.shape[1]
    x, y, z = p
    a = np.zeros(3)
    if not inside(p):
        return a
    fx, fy, fz = (x + 1.5) * r - 0.5, y * r - 0.5, z * r - 0.5
    base = (int(np.floor(fx)), int(np.floor(fy)), int(np.floor(fz)))
    tot = 0.0
    for dx in range(2):
        i = base[0] + dx
        if i < 0 or i >= 4 * r:
            continue
        # Do not mix across the part of the membrane that is solid.
        if (max(y, z) > 0.5 or y + z > 11 / 16) and 3 * r // 2 <= i < 5 * r // 2:
            continue
        for dy in range(2):
            j = base[1] + dy
            jj = min(r - 1, max(j, 0))
            for dz in range(2):
                k = base[2] + dz
                kk = min(r - 1, max(k, 0))
                q = grid[i, jj, kk]
                if np.isnan(q[0]):
                    continue
                w = (1.0 - abs(fx - i)) * (1.0 - abs(fy - j)) * (1.0 - abs(fz - k))
                tot += w
                a[0] += w * q[0]
                a[1] += w * q[1] * (-1 if j < 0 or j >= r else 1)
                a[2] += w * q[2] * (-1 if k < 0 or k >= r else 1)
    if tot:
        a /= tot
    wall_trace(a, x, y, z, r)
    if y == 0 or y == 1:
        a[1] = 0.0
    if z == 0 or z == 1:
        a[2] = 0.0
    return a


@njit(cache=True, inline="always")
def _dot3(a, b):
    # Numba's np.dot requires SciPy, which is optional for the solver.
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True)
def direction(grid, p):
    v = evaluate(grid, p)
    norm = np.sqrt(_dot3(v, v))
    return v / norm if norm > SPEED_FLOOR else np.zeros(3)


@njit(cache=True)
def clear_segment(a, b):
    """A chord may touch a solid face but enter the channel only at the opening."""
    if max(a[0], b[0]) <= 0.0 or min(a[0], b[0]) >= 1.0:
        return True
    for x in (0.0, 1.0):
        if min(a[0], b[0]) <= x <= max(a[0], b[0]) and a[0] != b[0]:
            f = (x - a[0]) / (b[0] - a[0])
            y = a[1] + f * (b[1] - a[1])
            z = a[2] + f * (b[2] - a[2])
            if y > 0.5 or z > 0.5 or y + z > 11 / 16:
                return False
    return True


@njit(cache=True)
def valid_trace(xyz):
    """Rounding near the octagonal rim must not move a chord into the solid."""
    for i in range(len(xyz)):
        if not inside(xyz[i]) or (i and not clear_segment(xyz[i - 1], xyz[i])):
            return False
    return True


@njit(cache=True)
def half_line(grid, start, ds):
    """RK4 in arc length, reducing the step near walls and stagnation points."""
    # Limit integration to six channel widths per direction.
    # Keep the local speed before normalizing the integration direction.
    buf = np.empty((int(6 / abs(ds)) + 1, 5))
    p = start.copy()
    for i in range(len(buf)):
        v = evaluate(grid, p)
        speed = np.sqrt(_dot3(v, v))
        if speed < SPEED_FLOOR:
            return buf[:i]
        buf[i, :3] = p
        buf[i, 3] = v[0]
        buf[i, 4] = speed
        k1 = v / speed
        # Normalising u removes the natural slowing near a zero. Retry
        # shorter steps instead of jumping through a wall or past a zero.
        h = ds
        for _ in range(14):
            b = p + 0.5 * h * k1
            k2 = direction(grid, b)
            c = p + 0.5 * h * k2
            k3 = direction(grid, c)
            d = p + h * k3
            k4 = direction(grid, d)
            q = p + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if (
                min(_dot3(k1, k2), _dot3(k1, k3), _dot3(k1, k4)) > 0.5
                and clear_segment(p, b)
                and clear_segment(p, c)
                and clear_segment(p, d)
                and inside(q)
                and clear_segment(p, q)
            ):
                p = q
                break
            h *= 0.5
        else:
            return buf[: i + 1]
    return buf


def paths(grid):
    """Integrate in both directions and retain turns when thinning each curve."""
    lines = []
    for xyz in SEEDS:
        seed = np.array(xyz, dtype=float)
        negative = half_line(grid, seed, -1 / 128)
        positive = half_line(grid, seed, 1 / 128)
        path = np.concatenate((negative[:0:-1], positive))
        if len(path) < 4:
            lines.append([])
            continue
        # Preserve turns and the endpoints of intervals where u_x changes sign.
        flips = np.flatnonzero(np.diff(path[:, 3] < 0))
        region = np.searchsorted([0.0, 1.0], path[:, 0])
        cuts = np.flatnonzero(np.diff(region))
        idx = np.unique(
            np.r_[np.arange(0, len(path), 3), len(path) - 1, flips, flips + 1, cuts, cuts + 1]
        )
        points = path[idx]
        # Explicit zeroes separate the two colours without moving the turning point.
        cross = np.flatnonzero(points[:-1, 3] * points[1:, 3] < 0)
        if len(cross):
            a, b = points[cross], points[cross + 1]
            q = a + (b - a) * (a[:, 3:4] / (a[:, 3:4] - b[:, 3:4]))
            q[:, 3] = 0
            for turn in q:
                # u_x changes sign, but the transverse flow can still be fast.
                turn[4] = np.linalg.norm(evaluate(grid, turn[:3])[1:])
            points = np.insert(points, cross + 1, q, axis=0)
        # Preserve the direction of even very slow flow near equilibrium.
        rounded = np.round(points[:, :3], 7)
        if valid_trace(rounded):
            points[:, :3] = rounded
        elif not valid_trace(points[:, :3]):
            raise ValueError("A streamline crosses a solid face.")
        lines.append(points.tolist())
    return lines


def snapshot(centers, volumes, n, velocity, r, t):
    """Return streamlines, reverse-flow samples and volume-weighted statistics."""
    velocity = _cell_velocity(n, velocity)
    # Vacuum contributes to reservoir volume, but has no velocity.
    occupied = n > 0
    right = centers[:, 0] > 1
    gas_right = occupied & right
    backwards = gas_right & (velocity[:, 0] < -1e-12)
    minimum = fraction = None
    if gas_right.any():
        minimum = float(velocity[gas_right, 0].min())
        fraction = round(float(volumes[backwards].sum() / volumes[right].sum()), 8)
    speed = np.linalg.norm(velocity, axis=1)
    corner = np.argmin(np.sum((centers - [1.0, 1.0, 1.0]) ** 2, axis=1))

    # Use the same random sample in all frames. Statistics use every cell.
    rng = np.random.default_rng(20)
    probability = min(1.0, 0.3 * (32 / r) ** 3) * volumes / volumes.max()
    shown = backwards & (rng.random(len(centers)) < probability)
    cloud = np.column_stack((np.round(centers[shown], 5), speed[shown]))
    peak = float(speed[occupied].max()) if occupied.any() else None
    lines = []
    if peak is not None and peak > SPEED_FLOOR:
        lines = paths(_project(centers, volumes * n, velocity, r))
    return {
        "t": float(t),
        "minimum": minimum,
        "mean": float(np.average(n[right], weights=volumes[right])),
        "peak": peak,
        "corner": float(velocity[corner, 0]) if occupied[corner] else None,
        "corner_n": float(n[corner]),
        "fraction": fraction,
        "cloud": cloud.tolist(),
        "lines": lines,
    }


def archive_grid(data) -> tuple[int, float | None]:
    """Read nodes per axis and cutoff. Legacy files counted nodes on each half-axis."""
    if "nodes" in data:
        return int(data["nodes"]), float(data["cutoff"])
    return 2 * int(data["velocity_order"]), None


def long_fields(early, late):
    """Interleave two archives on the same mesh and verify overlapping frames."""
    if archive_grid(early) != archive_grid(late):
        raise ValueError("Cannot combine fields on different momentum grids.")
    for key in ("centers", "volumes", "zones", "right_density", "resolution"):
        np.testing.assert_array_equal(early[key], late[key], err_msg=f"Different {key}")

    # Collapse floating point noise such as 199 * 0.05 and 9.95.
    raw_times = np.concatenate((early["times"], late["times"]))
    times = np.array([float(f"{t:.15g}") for t in raw_times])
    order = np.argsort(times, kind="stable")
    times = times[order]
    duplicates = np.flatnonzero(np.diff(times) == 0)
    keep = np.ones(len(times), dtype=bool)
    keep[duplicates + 1] = False

    fields = []
    for key in ("density", "velocity"):
        values = np.concatenate((early[key], late[key]))
        if len(duplicates):
            np.testing.assert_allclose(
                values[order[duplicates]],
                values[order[duplicates + 1]],
                atol=2e-12,
                rtol=0,
                err_msg=f"Inconsistent {key} at overlapping times",
            )
        fields.append(values[order[keep]])
    return times[keep], *fields
