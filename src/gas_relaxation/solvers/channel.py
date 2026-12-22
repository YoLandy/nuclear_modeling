"""First-order free molecular transport with unit-temperature Maxwell boundaries.

The evolved unknown is g = f / M, where M is the unit-density Maxwellian.
With unit mass the velocities are the nodes of the same uniform momentum
grid as in relaxation. The integration weights include the Maxwellian M.
"""

from collections.abc import Callable
from math import ceil
from numbers import Integral
from typing import NamedTuple

import numpy as np

from ..diagnostics import ChannelFields, channel_moments
from ..grids.channel import (
    CENTER_SYMMETRY,
    CHANNEL,
    DOWNSTREAM,
    INLET,
    INTERIOR,
    PITCH_SYMMETRY,
    UPSTREAM,
    ChannelMesh,
)
from ..grids.momentum import GridSpec
from ..model import Distribution, Floats, Species
from ..transport.finite_volume import advance_full, advance_symmetric


def _initial_distribution(x: Floats, velocity_count: int, right_density: float) -> Floats:
    """At rest and T=1, g=f/M is constant across velocities in each cell."""
    if not np.isfinite(right_density) or right_density < 0:
        raise ValueError("Right density must be finite and nonnegative.")
    density = np.where(x < 0.5, 1.0, right_density)
    return np.broadcast_to(density[:, None], (len(x), velocity_count)).copy()


class FreeMolecularTransport:
    """Upwind transport on hexes and triangular prisms with a unit-mass gas.

    Each momentum axis uses `nodes` cell centres in [-cutoff, cutoff].
    An even count keeps the two signs of p_x in equal contiguous blocks.
    """

    def __init__(
        self, mesh: ChannelMesh, nodes: int = 16, *, cutoff: float = 5.0, cfl: float = 0.9
    ):
        if not 0 < cfl <= 1:
            raise ValueError("CFL must be in (0, 1].")
        if not isinstance(nodes, Integral) or nodes < 4 or nodes % 2:
            raise ValueError("The channel needs an even number of nodes per axis, at least 4.")
        self.mesh = mesh
        spec = GridSpec((nodes,) * 3, cutoff)
        gas = Species(mass=1.0, concentration=1.0, temperature=1.0, drift_x=0.0, grid=spec)
        bath = Distribution.maxwellian(gas)
        self.grid = bath.grid
        self.weights = bath.values * self.grid.cell_volume
        # The truncated midpoint rule reproduces unit density, but T is approximate.
        speed_squared = np.sum(self.grid.points**2, axis=1)
        self.equilibrium_temperature = float(self.weights @ speed_squared / 3)
        indices = np.arange(len(self.grid.points)).reshape(spec.shape)
        self.mirror = np.stack([np.flip(indices, axis=i).ravel() for i in range(3)])

        interior = mesh.neighbor >= 0
        # One record for each cell-face incidence, normal pointing out of that cell.
        cell = np.r_[mesh.owner, mesh.neighbor[interior]]
        order = cell.argsort(kind="stable")
        cell = cell[order]
        self.offsets = np.r_[0, np.cumsum(np.bincount(cell))]
        self.donor = np.r_[mesh.neighbor, mesh.owner[interior]][order]
        self.tag = np.r_[mesh.tags, mesh.tags[interior]][order]
        areas = np.vstack((mesh.area_vectors, -mesh.area_vectors[interior]))[order]
        oriented = areas / mesh.volumes[cell, None]
        # A handful of distinct A*n/V vectors and cell shapes suffice even for
        # a large mesh. Reuse their velocity coefficients in every time step.
        # NumPy 2.0.0 returns (N, 1) inverse indices for axis=0. Keep indexing pairwise.
        unique, kind = np.unique(oriented, axis=0, return_inverse=True)
        self.kind = kind.reshape(-1)
        self.axis = np.argmax(np.abs(unique), axis=1)
        symmetry = np.isin(self.tag, (PITCH_SYMMETRY, CENTER_SYMMETRY))
        if np.any(np.count_nonzero(oriented[symmetry], axis=1) != 1):
            raise ValueError("Symmetry planes must be axis aligned.")
        counts = np.zeros((len(mesh.volumes), len(unique)), dtype=np.int16)
        np.add.at(counts, (cell, self.kind), 1)
        shapes, shape = np.unique(counts, axis=0, return_inverse=True)
        self.shape = shape.reshape(-1)
        normal_speed = unique @ self.grid.points.T
        self.in_rate = np.maximum(-normal_speed, 0.0)
        out_rate = np.maximum(normal_speed, 0.0)
        self.loss_rate = shapes @ out_rate
        if not np.allclose(self.loss_rate, shapes @ self.in_rate, rtol=1e-7, atol=1e-12):
            raise ValueError("Unbalanced face rates for a cell shape.")
        self.max_rate = float(self.loss_rate.max())
        self.dt_limit = cfl / self.max_rate
        self.out_weight = out_rate * self.weights
        self.wall_weights = self.out_weight / (self.in_rate @ self.weights)[:, None]

    def initial(self, right_density: float = 0.0) -> Floats:
        """At rest, T=1, with densities 1 and right_density across x/W=0.5."""
        return _initial_distribution(self.mesh.centers[:, 0], len(self.weights), right_density)

    def fields(self, g: Floats) -> ChannelFields:
        """Evaluate the moments of f = g M in each supplied spatial cell."""
        return channel_moments(g, self.grid, self.weights)

    def _step_count(self, interval: float) -> int:
        if not np.isfinite(interval) or interval <= 0:
            raise ValueError("Interval must be finite and positive.")
        return ceil(interval / self.dt_limit)

    def time_step(self, interval: float = 0.05) -> float:
        """Largest uniform CFL-safe step that divides the output interval."""
        return interval / self._step_count(interval)

    def advance(self, g: Floats, interval: float) -> tuple[int, float]:
        """Advance g in place. Return the step count and integrated net influx at AH."""
        if g.shape != (len(self.mesh.volumes), len(self.weights)) or g.dtype != np.float64:
            raise ValueError("Expected a float64 distribution for this mesh and momentum grid.")
        steps = self._step_count(interval)
        dt = interval / steps
        inflow = dt * self.in_rate
        retain = 1.0 - dt * self.loss_rate
        flux_in = inflow @ self.weights
        flux_out = dt * self.out_weight
        scratch = np.empty_like(g)
        current, target = g, scratch
        added = 0.0
        for _ in range(steps):
            added += advance_full(
                current,
                target,
                self.offsets,
                self.donor,
                self.tag,
                self.kind,
                inflow,
                self.wall_weights,
                self.axis,
                self.mirror,
                retain,
                self.shape,
                self.mesh.volumes,
                flux_in,
                flux_out,
            )
            current, target = target, current
        if current is not g:
            g[:] = current
        return steps, added


class SymmetricChannel:
    """Use exact y/z interchange symmetry for long channel runs.

    The spatial and velocity rules, time step and fluxes are unchanged. The
    computational domain stores one cell of each pair (x,y,z), (x,z,y). A
    crossing of the diagonal also exchanges v_y and v_z. For x < 0 particles
    with v_x > 0 see only the uniform bath and lateral symmetry planes, so
    their distribution is known for the entire run.
    """

    def __init__(self, solver: FreeMolecularTransport, dt: float, *, right_density: float = 0.0):
        if not 0 < dt <= solver.dt_limit:
            raise ValueError("Invalid step for the selected CFL.")
        self.solver = solver
        self.dt = dt
        self.right_density = right_density
        mesh = solver.mesh
        x, y, z = mesh.centers.T
        self.keep = keep = np.flatnonzero(y <= z)
        # Integer keys also distinguish the two triangles within a square.
        xyz = np.rint(6 * mesh.resolution * mesh.centers).astype(int)
        index = {tuple(xyz[i]): k for k, i in enumerate(keep)}
        self.mapping = np.array([index[a, min(b, c), max(b, c)] for a, b, c in xyz])
        self.swap = y > z
        indices = np.arange(len(solver.weights)).reshape(solver.grid.spec.shape)
        self.perm = indices.swapaxes(1, 2).ravel()
        perms = np.vstack((solver.mirror, self.perm))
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
        self.g = _initial_distribution(x[keep], len(solver.weights), right_density)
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
            added += advance_symmetric(self.g, self.scratch, *self.args)
            self.g, self.scratch = self.scratch, self.g
        return added

    def expand_vectors(self, vectors: Floats) -> Floats:
        """Restore full vector fields by swapping the transverse components."""
        full = vectors[self.mapping]
        full[self.swap] = full[self.swap][:, [0, 2, 1]]
        return full

    def fields(self) -> ChannelFields:
        """Recover full moments without allocating the full distribution."""
        reduced = self.solver.fields(self.g)
        velocity = self.expand_vectors(reduced.velocity)
        return ChannelFields(
            reduced.density[self.mapping], velocity, reduced.temperature[self.mapping]
        )

    def expand(self) -> Floats:
        """Reconstruct the quarter-domain distribution in the original cell order."""
        full = self.g[self.mapping]
        full[self.swap] = full[self.swap][:, self.perm]
        return full


class ChannelBalance(NamedTuple):
    """Conservation diagnostics for one output time, in balance.csv column order."""

    t: float
    steps: int
    dt: float
    max_cfl: float
    particles: float
    net_in_AH: float
    residual: float
    n_left_mean: float
    n_channel_mean: float
    n_right_mean: float
    min_g: float
    max_g: float


class ChannelResult(NamedTuple):
    times: Floats
    fields: ChannelFields
    balance: list[ChannelBalance]


def interval_count(duration: float, interval: float) -> int:
    """Validate the sampling schedule and return the number of output intervals."""
    if not (np.isfinite(interval) and interval > 0 and np.isfinite(duration)):
        raise ValueError("A finite duration and positive output interval are required.")
    count = round(duration / interval)
    if count < 1 or not np.isclose(count * interval, duration, atol=1e-12, rtol=0):
        raise ValueError("Duration must be a positive multiple of the output interval.")
    return count


def solve_channel(
    solver: FreeMolecularTransport,
    *,
    duration: float,
    interval: float = 0.05,
    right_density: float = 0.0,
    on_sample: Callable[[ChannelBalance], None] | None = None,
) -> ChannelResult:
    """Advance the full quarter domain and collect fields without performing file I/O."""
    count = interval_count(duration, interval)
    mesh = solver.mesh
    g = solver.initial(right_density)
    times = np.arange(count + 1) * interval
    shape = (len(times), len(g))
    fields = ChannelFields(np.empty(shape), np.empty((*shape, 3)), np.empty(shape))
    # In the initial Maxwellian each column of g is the density.
    initial_number = float(mesh.volumes @ g[:, 0])
    g_min, g_max = sorted((1.0, right_density))
    tolerance = 1e-11 * g_max
    regions = [mesh.zones == z for z in (UPSTREAM, CHANNEL, DOWNSTREAM)]
    balance = []
    number_in = dt = 0.0
    steps = 0
    for j, t in enumerate(times):
        if j:
            nsteps, added = solver.advance(g, interval)
            dt = interval / nsteps
            steps += nsteps
            number_in += added
        current = solver.fields(g)
        fields.density[j] = current.density
        fields.velocity[j] = current.velocity
        fields.temperature[j] = current.temperature
        total = float(mesh.volumes @ current.density)
        residual = total - initial_number - number_in
        means = [float(np.average(current.density[r], weights=mesh.volumes[r])) for r in regions]
        low, high = float(g.min()), float(g.max())
        if not (
            max(0.0, g_min - tolerance) <= low <= high <= g_max + tolerance
            and abs(residual) < 1e-10 * g_max
        ):
            raise ArithmeticError(f"t={t}: min={low}, max={high}, balance={residual}")
        filled = current.density > 0
        if not (
            np.isfinite(current.velocity[filled]).all()
            and np.isfinite(current.temperature[filled]).all()
            and np.all(current.temperature[filled] >= -1e-12)
        ):
            raise ArithmeticError(f"Invalid moments at t={t}")
        sample = ChannelBalance(
            t, steps, dt, dt * solver.max_rate, total, number_in, residual, *means, low, high
        )
        balance.append(sample)
        if on_sample is not None:
            on_sample(sample)
    return ChannelResult(times, fields, balance)
