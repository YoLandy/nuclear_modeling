"""Two-point conservative projection for collisions within one gas."""

from dataclasses import dataclass

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..model import Distribution, Floats, MomentumGrid
from .sampling import CollisionBatch, Indices


@dataclass(frozen=True, slots=True)
class PairProjection:
    # Two outgoing pairs with the same total momentum as the incoming pair.
    nodes: Indices
    upper_weight: Floats
    valid: NDArray[np.bool_]


def cutoff_mask(grid: MomentumGrid) -> NDArray[np.bool_]:
    squared_momenta = np.einsum("ij,ij->i", grid.points, grid.points)
    return squared_momenta <= grid.spec.cutoff**2


def project_pairs(
    grid: MomentumGrid,
    batch: CollisionBatch,
    *,
    inside_cutoff: NDArray[np.bool_] | None = None,
) -> PairProjection:
    if inside_cutoff is None:
        inside_cutoff = cutoff_mask(grid)
    return PairProjection(
        *_project_pairs(
            grid.points,
            grid.spec.shape,
            grid.spec.cutoff,
            grid.spacing,
            batch.incoming_a,
            batch.incoming_b,
            batch.outgoing_a,
            inside_cutoff,
        )
    )


@njit(cache=True)
def _distance_squared(a, b):
    dx, dy, dz = a[0] - b[0], a[1] - b[1], a[2] - b[2]
    return dx * dx + dy * dy + dz * dz


@njit(cache=True)
def _inside(ix, iy, iz, nx, ny, nz):
    return 0 <= ix < nx and 0 <= iy < ny and 0 <= iz < nz


@njit(cache=True)
def _project_pairs(points, shape, cutoff, spacing, ia, ib, outgoing, inside_cutoff):
    nx, ny, nz = shape
    x_stride = ny * nz
    result = np.zeros((len(ia), 4), dtype=np.int64)
    upper_weight = np.zeros(len(ia))
    valid = np.zeros(len(ia), dtype=np.bool_)
    corners = np.empty((8, 2), dtype=np.int64)
    energies = np.empty(8)

    for i in range(len(ia)):
        a, b = ia[i], ib[i]
        exact_energy = 0.25 * _distance_squared(points[a], points[b])
        sx = a // x_stride + b // x_stride
        sy = (a // nz) % ny + (b // nz) % ny
        sz = a % nz + b % nz
        px, py, pz = outgoing[i]
        ix = int(np.floor((px + cutoff) / spacing[0] - 0.5))
        iy = int(np.floor((py + cutoff) / spacing[1] - 0.5))
        iz = int(np.floor((pz + cutoff) / spacing[2] - 0.5))

        count, nearest = 0, -1
        nearest_distance = np.inf
        for k in range(8):
            x, y, z = ix + (k & 1), iy + ((k >> 1) & 1), iz + (k >> 2)
            rx, ry, rz = sx - x, sy - y, sz - z
            if not (_inside(x, y, z, nx, ny, nz) and _inside(rx, ry, rz, nx, ny, nz)):
                continue

            node = (x * ny + y) * nz + z
            partner = (rx * ny + ry) * nz + rz
            if not inside_cutoff[node] or not inside_cutoff[partner]:
                continue

            point, reflected = points[node], points[partner]
            corners[count, 0], corners[count, 1] = node, partner
            energies[count] = 0.25 * _distance_squared(point, reflected)
            distance = _distance_squared(outgoing[i], point)
            if distance < nearest_distance:
                nearest, nearest_distance = count, distance
            count += 1

        if nearest < 0:
            continue

        nearest_energy = energies[nearest]
        tolerance = 8 * np.finfo(np.float64).eps * max(1.0, exact_energy, nearest_energy)
        if abs(nearest_energy - exact_energy) <= tolerance:
            low, high = nearest, nearest
        else:
            other = -1
            best_distance = np.inf
            nearest_point = points[corners[nearest, 0]]
            for k in range(count):
                if (
                    nearest_energy < exact_energy <= energies[k]
                    or energies[k] <= exact_energy < nearest_energy
                ):
                    distance = _distance_squared(nearest_point, points[corners[k, 0]])
                    if distance < best_distance:
                        other, best_distance = k, distance
            if other < 0:
                continue

            low, high = (nearest, other) if nearest_energy < exact_energy else (other, nearest)
            upper_weight[i] = (exact_energy - energies[low]) / (energies[high] - energies[low])

        result[i, :2] = corners[low]
        result[i, 2:] = corners[high]
        valid[i] = True

    return result, upper_weight, valid


def prepare_self(
    state: Distribution,
    batch: CollisionBatch,
    *,
    inside_cutoff: NDArray[np.bool_] | None = None,
) -> tuple[Indices, Indices, Indices, Floats, Floats]:
    """Project pairs once for cells with the same momentum grid and species mass."""
    projection = project_pairs(state.grid, batch, inside_cutoff=inside_cutoff)
    valid = projection.valid
    ia, ib = batch.incoming_a[valid], batch.incoming_b[valid]
    nodes, weights = projection.nodes[valid], projection.upper_weight[valid]
    relative_speed = (
        np.linalg.norm(state.grid.points[ia] - state.grid.points[ib], axis=1) / state.species.mass
    )
    return ia, ib, nodes, weights, relative_speed


def advance_self(
    state: Distribution,
    batch: CollisionBatch,
    scale: float,
    *,
    inside_cutoff: NDArray[np.bool_] | None = None,
) -> int:
    pairs = prepare_self(state, batch, inside_cutoff=inside_cutoff)
    ia, ib, nodes, weights, _ = pairs
    rates = self_rates(state.values, *pairs)
    amounts = rates * (scale / state.grid.cell_volume)
    if not np.isfinite(amounts).all():
        raise FloatingPointError("Self-collision integral produced a non-finite transfer.")
    return apply_self_transfers(state.values, ia, ib, nodes, weights, amounts)


@njit(cache=True)
def self_rates(values, ia, ib, nodes, weights, speeds):
    """Evaluate the two-point collision rates on one local distribution."""
    rates = np.zeros(len(ia))
    for i in range(len(ia)):
        p, q, r, s = nodes[i]
        lower = values[p] * values[q]
        if lower <= 1e-13:
            continue
        weight = weights[i]
        upper = values[r] * values[s]
        if weight == 0:
            outgoing = lower
        elif upper == 0:
            outgoing = 0.0
        else:
            outgoing = np.exp((1 - weight) * np.log(lower) + weight * np.log(upper))
        rates[i] = (values[ia[i]] * values[ib[i]] - outgoing) * speeds[i]
    return rates


@njit(cache=True)
def apply_self_transfers(values, ia, ib, nodes, weights, amounts):
    """Combine all contributions to each node before checking positivity."""
    unique_nodes = np.empty(6, dtype=np.int64)
    changes = np.empty(6)
    applied = 0

    for i in range(len(ia)):
        amount = amounts[i]
        if amount == 0:
            continue
        p, q, r, s = nodes[i]
        upper = weights[i] * amount
        lower = amount - upper
        count = 0

        for node, change in zip(
            (ia[i], ib[i], p, q, r, s), (-amount, -amount, lower, lower, upper, upper)
        ):
            j = 0
            while j < count and unique_nodes[j] != node:
                j += 1
            if j == count:
                unique_nodes[count], changes[count] = node, change
                count += 1
            else:
                changes[j] += change

        nonnegative = True
        for j in range(count):
            if values[unique_nodes[j]] + changes[j] < 0:
                nonnegative = False
                break
        if nonnegative:
            for j in range(count):
                values[unique_nodes[j]] += changes[j]
            applied += 1

    return applied
