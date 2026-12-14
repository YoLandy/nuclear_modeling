"""Five-node projection that conserves mass, momentum and kinetic energy."""

from dataclasses import dataclass

import numpy as np
from numba import njit
from numpy.typing import NDArray

from .collisions import Indices
from .model import Floats, MomentumGrid


@dataclass(frozen=True, slots=True)
class Projection:
    nodes: Indices
    weights: Floats
    valid: NDArray[np.bool_]


def project(grid: MomentumGrid, momenta: Floats) -> Projection:
    return Projection(*_project(momenta, grid.spec.shape, grid.spec.cutoff, grid.spacing))


@njit(cache=True)
def _project(momenta, shape, cutoff, spacing):
    nodes = np.zeros((len(momenta), 5), dtype=np.int64)
    weights = np.zeros((len(momenta), 5), dtype=np.float64)
    valid = np.zeros(len(momenta), dtype=np.bool_)
    nx, ny, nz = shape
    dx, dy, dz = spacing
    norm_factor = 2 * (dx * dx + dy * dy + dz * dz)

    for i in range(len(momenta)):
        px, py, pz = momenta[i]
        if not (-cutoff <= px < cutoff and -cutoff <= py < cutoff and -cutoff <= pz < cutoff):
            continue

        # A cell contains exactly those momenta closest to its centre.
        ix = int(np.floor((px + cutoff) / dx))
        iy = int(np.floor((py + cutoff) / dy))
        iz = int(np.floor((pz + cutoff) / dz))
        if not (0 < ix < nx - 1 and 0 < iy < ny - 1 and 0 < iz < nz - 1):
            continue

        sx = (px + cutoff) / dx - (ix + 0.5)
        sy = (py + cutoff) / dy - (iy + 0.5)
        sz = (pz + cutoff) / dz - (iz + 0.5)
        ax, ay, az = abs(sx), abs(sy), abs(sz)
        offset_x = (1 if sx >= 0 else -1) * ny * nz
        offset_y = (1 if sy >= 0 else -1) * nz
        offset_z = 1 if sz >= 0 else -1
        centre = (ix * ny + iy) * nz + iz

        # The diagonal weight enforces the second moment, also for unequal spacings.
        diagonal = (
            dx * dx * (sx * sx - ax) + dy * dy * (sy * sy - ay) + dz * dz * (sz * sz - az)
        ) / norm_factor
        nodes[i, 0] = centre
        nodes[i, 1] = centre + offset_x
        nodes[i, 2] = centre + offset_y
        nodes[i, 3] = centre + offset_z
        nodes[i, 4] = centre - offset_x - offset_y - offset_z
        weights[i, 0] = 1 - ax - ay - az - 4 * diagonal
        weights[i, 1] = ax + diagonal
        weights[i, 2] = ay + diagonal
        weights[i, 3] = az + diagonal
        weights[i, 4] = diagonal
        valid[i] = True

    return nodes, weights, valid
