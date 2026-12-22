"""Use exact y/z interchange symmetry for long channel runs.

The spatial and velocity rules, time step and fluxes are unchanged. The
computational domain stores one cell of each pair (x,y,z), (x,z,y). A
crossing of the diagonal also exchanges v_y and v_z. For x < 0 particles
with v_x > 0 see only the uniform bath and lateral symmetry planes, so
their distribution is known for the entire run.
"""

from numbers import Integral

import numpy as np
from numba import njit, prange

from ..model import Floats
from .mesh import CENTER_SYMMETRY, INLET, INTERIOR, PITCH_SYMMETRY
from .transport import Fields, FreeMolecularTransport, _initial_distribution, moments


@njit(cache=True, parallel=True)
def _batch_step(
    g,
    target,
    first,
    offsets,
    donor,
    tag,
    kind,
    rates,
    wall,
    permutations,
    retain,
    shape,
    inlet,
    weights,
    volumes,
    order,
):
    """Leave the known incoming half of the upstream distribution untouched."""
    net = 0.0
    for cell in prange(len(order)):
        i = order[cell]
        stop = g.shape[1] if not first[i] else g.shape[1] // 2
        for k in range(stop):
            target[i, k] = retain[shape[i], k] * g[i, k]
        for f in range(offsets[i], offsets[i + 1]):
            j = donor[f]
            b = tag[f]
            r = kind[f]
            if b == INLET:
                missing = 0.0
                for k in range(stop):
                    missing += weights[r, k] * (1.0 - g[i, k])
                net += volumes[i] * missing
                continue
            if first[i] and r == inlet:  # -x face contributes only to v_x > 0
                continue
            if b == INTERIOR:
                for k in range(stop):
                    target[i, k] += rates[r, k] * g[j, k]
            elif b < 0:
                for k in range(stop):
                    target[i, k] += rates[r, k] * g[j, permutations[-b - 1, k]]
            else:
                factor = 0.0
                for k in range(g.shape[1]):
                    factor += wall[r, k] * g[i, k]
                for k in range(stop):
                    target[i, k] += rates[r, k] * factor
    return net


class SymmetricChannel:
    """Reduced storage for the fixed Maxwellian initial and inlet condition."""

    def __init__(self, solver: FreeMolecularTransport, dt: float, *, right_density: float = 0.0):
        if not 0 < dt <= solver.dt_limit:
            raise ValueError("Invalid step for the selected CFL.")
        self.solver = solver
        self.dt = dt
        self.right_density = right_density
        mesh, rule = solver.mesh, solver.rule
        x, y, z = mesh.centers.T
        self.keep = keep = np.flatnonzero(y <= z)
        # Integer keys also distinguish the two triangles within a square.
        xyz = np.rint(6 * mesh.resolution * mesh.centers).astype(int)
        index = {tuple(xyz[i]): k for k, i in enumerate(keep)}
        self.mapping = np.array([index[a, min(b, c), max(b, c)] for a, b, c in xyz])
        self.swap = y > z
        width = round(len(rule.points) ** (1 / 3))
        self.perm = np.arange(width**3).reshape((width,) * 3).swapaxes(1, 2).ravel()
        if not np.array_equal(rule.points[self.perm], rule.points[:, [0, 2, 1]]):
            raise ValueError("Expected velocities symmetric under interchange of y and z.")
        if not np.allclose(rule.weights[self.perm], rule.weights, rtol=1e-14, atol=0):
            raise ValueError("Expected symmetric velocity weights.")
        if not np.array_equal(rule.points[:, 0] < 0, np.arange(width**3) < width**3 // 2):
            raise ValueError("Expected negative then positive x velocities in equal groups.")
        perms = np.vstack((rule.mirror, self.perm))
        first = x[keep] < 0
        sizes = np.diff(solver.offsets)
        offsets = np.r_[0, np.cumsum(sizes[keep])]
        cells = np.repeat(np.arange(len(x)), sizes)
        active = ~self.swap[cells]
        tag, kind = solver.tag[active], solver.kind[active]
        source = solver.donor[active]
        boundary = tag != INTERIOR
        source[boundary] = cells[active][boundary]
        # Negative tags encode permutation rows as -(row + 1). The first
        # three rows reflect in coordinate planes, the last one swaps y/z.
        diagonal = (tag == INTERIOR) & self.swap[source]
        tag[diagonal] = -len(perms)
        symmetric = np.isin(tag, (PITCH_SYMMETRY, CENTER_SYMMETRY))
        tag[symmetric] = -1 - solver.axis[kind[symmetric]]
        donor = self.mapping[source]
        volumes = mesh.volumes[keep] * np.bincount(self.mapping)
        inlet = kind[tag == INLET][0]
        # Interleave one upstream and one downstream cell to balance thread work.
        order = np.arange(len(keep))
        if len(keep) % 2 == 0:
            order = order.reshape(2, -1).T.ravel()
        self.args = (
            first,
            offsets,
            donor,
            tag,
            kind,
            dt * solver.in_rate,
            solver.wall_weights,
            perms,
            1.0 - dt * solver.loss_rate,
            solver.shape[keep],
            inlet,
            dt * solver.out_weight,
            volumes,
            order,
        )
        self.g = _initial_distribution(x[keep], len(rule.weights), right_density)
        self.scratch = self.g.copy()

    def restore(self, g: Floats) -> None:
        """Restore both buffers since the known upstream half is skipped on every step."""
        if g.shape != self.g.shape or g.dtype != self.g.dtype:
            raise ValueError("Expected a float64 distribution of the reduced shape.")
        if not (g.min() >= 0 and np.isfinite(g.max())):
            raise ValueError("Distribution must be finite and nonnegative.")
        self.g[:] = g
        self.scratch[:] = g

    def advance(self, steps: int) -> float:
        """Advance a fixed number of time steps and return the integrated net influx."""
        if not isinstance(steps, Integral) or steps < 0:
            raise ValueError("Expected a nonnegative integer step count.")
        added = 0.0
        for _ in range(steps):
            added += _batch_step(self.g, self.scratch, *self.args)
            self.g, self.scratch = self.scratch, self.g
        return added

    def expand_vectors(self, vectors: Floats) -> Floats:
        """Restore full vector fields by swapping the transverse components."""
        full = vectors[self.mapping]
        full[self.swap] = full[self.swap][:, [0, 2, 1]]
        return full

    def fields(self) -> Fields:
        """Recover full moments without allocating the full distribution."""
        reduced = moments(self.g, self.solver.rule)
        velocity = self.expand_vectors(reduced.velocity)
        return Fields(reduced.density[self.mapping], velocity, reduced.temperature[self.mapping])

    def expand(self) -> Floats:
        """Reconstruct the quarter-domain distribution in the original cell order."""
        full = self.g[self.mapping]
        full[self.swap] = full[self.swap][:, self.perm]
        return full
