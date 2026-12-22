"""First-order free molecular transport with unit-temperature Maxwell boundaries.

The evolved unknown is g = f / M, where M is the unit-density Maxwellian.
The velocity quadrature already includes M. This representation is specific to
the isothermal inlet and walls of this test, not a general collision solver.
"""

from dataclasses import dataclass
from math import ceil

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from ..model import Floats
from .mesh import CENTER_SYMMETRY, INLET, INTERIOR, PITCH_SYMMETRY, ChannelMesh


@dataclass(frozen=True)
class VelocityRule:
    """Discrete velocities, Maxwellian weights and reflection indices by axis."""

    points: Floats
    weights: Floats
    mirror: NDArray[np.int64]


def maxwell_rule(order: int) -> VelocityRule:
    """Tensor product of Gaussian rules on each half of N(0, 1).

    Stieltjes recurrence for the half-normal measure, integrated on [0, 12]
    with a high-order auxiliary Legendre rule. Splitting at zero resolves
    half-space moments at axis-aligned faces without a zero velocity node.
    """
    if not isinstance(order, int) or not 2 <= order <= 16:
        raise ValueError("Use 2 to 16 positive nodes per velocity axis.")
    x, w = np.polynomial.legendre.leggauss(128)
    x = 6.0 * (1.0 + x)
    w *= np.exp(-0.5 * x**2)
    p = np.sqrt(w / w.sum())
    previous = np.zeros_like(p)
    beta = 0.0
    jacobi = np.zeros((order, order))
    for i in range(order):
        alpha = p @ (x * p)
        jacobi[i, i] = alpha
        if i:
            jacobi[i - 1, i] = jacobi[i, i - 1] = beta
        remainder = (x - alpha) * p - beta * previous
        beta = np.linalg.norm(remainder)
        p, previous = remainder / beta, p
    v, basis = np.linalg.eigh(jacobi)
    half_weights = 0.5 * basis[0] ** 2
    v = np.r_[-v[::-1], v]
    w = np.r_[half_weights[::-1], half_weights]
    points = np.stack(np.meshgrid(v, v, v, indexing="ij"), axis=-1).reshape(-1, 3)
    weights = (w[:, None, None] * w[None, :, None] * w[None, None, :]).ravel()
    indices = np.arange(len(points)).reshape((2 * order,) * 3)
    mirror = np.stack([np.flip(indices, axis=i).ravel() for i in range(3)])
    return VelocityRule(points, weights, mirror)


@dataclass(frozen=True)
class Fields:
    density: Floats
    velocity: Floats
    temperature: Floats


def moments(g: Floats, rule: VelocityRule) -> Fields:
    """Number density, mean velocity and temperature for m=k_B=1.

    In vacuum neither velocity nor temperature is defined.
    """
    n = g @ rule.weights
    v = rule.points
    means = g @ (rule.weights[:, None] * np.column_stack((v, (v * v).sum(axis=1))))
    vacuum = n == 0
    means[vacuum] = np.nan
    means /= np.where(vacuum, 1.0, n)[:, None]
    u = means[:, :3]
    temperature = (means[:, 3] - (u * u).sum(axis=1)) / 3.0
    return Fields(n, u, temperature)


def _initial_distribution(x: Floats, velocity_count: int, right_density: float) -> Floats:
    """At rest and T=1, g=f/M is constant across velocities in each cell."""
    if not np.isfinite(right_density) or right_density < 0:
        raise ValueError("Right density must be finite and nonnegative.")
    density = np.where(x < 0.5, 1.0, right_density)
    return np.broadcast_to(density[:, None], (len(x), velocity_count)).copy()


@njit(cache=True, parallel=True)
def _step(
    g,
    target,
    offsets,
    donor,
    tag,
    kind,
    inflow,
    wall_weights,
    axis,
    mirror,
    retain,
    shape,
    volumes,
    flux_in,
    flux_out,
):
    """Gather old-time upwind traces. Only AH can change the particle number."""
    added = 0.0
    nv = g.shape[1]
    for i in prange(g.shape[0]):
        for k in range(nv):
            target[i, k] = retain[shape[i], k] * g[i, k]
        for face in range(offsets[i], offsets[i + 1]):
            r = kind[face]
            bc = tag[face]
            if bc == INTERIOR:
                j = donor[face]
                for k in range(nv):
                    target[i, k] += inflow[r, k] * g[j, k]
            elif bc == INLET:  # AH, prescribed g=1 for incoming velocities only
                net = 0.0
                for k in range(nv):
                    target[i, k] += inflow[r, k]
                    net += flux_out[r, k] * g[i, k]
                added += volumes[i] * (flux_in[r] - net)
            elif bc == PITCH_SYMMETRY or bc == CENTER_SYMMETRY:
                a = axis[r]
                for k in range(nv):
                    target[i, k] += inflow[r, k] * g[i, mirror[a, k]]
            else:  # diffuse Maxwell wall: separate normalization on each face
                density = 0.0
                for k in range(nv):
                    density += wall_weights[r, k] * g[i, k]
                for k in range(nv):
                    target[i, k] += inflow[r, k] * density
    return added


class FreeMolecularTransport:
    """Static finite-volume stencil on hexes and triangular prisms."""

    def __init__(self, mesh: ChannelMesh, rule: VelocityRule, *, cfl: float = 0.9):
        if not 0 < cfl <= 1:
            raise ValueError("CFL must be in (0, 1].")
        self.mesh = mesh
        self.rule = rule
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
        unique, self.kind = np.unique(oriented, axis=0, return_inverse=True)
        self.axis = np.argmax(np.abs(unique), axis=1)
        symmetry = np.isin(self.tag, (PITCH_SYMMETRY, CENTER_SYMMETRY))
        if np.any(np.count_nonzero(oriented[symmetry], axis=1) != 1):
            raise ValueError("Symmetry planes must be axis aligned.")
        counts = np.zeros((len(mesh.volumes), len(unique)), dtype=np.int16)
        np.add.at(counts, (cell, self.kind), 1)
        shapes, self.shape = np.unique(counts, axis=0, return_inverse=True)
        normal_speed = unique @ rule.points.T
        self.in_rate = np.maximum(-normal_speed, 0.0)
        out_rate = np.maximum(normal_speed, 0.0)
        self.loss_rate = shapes @ out_rate
        if not np.allclose(self.loss_rate, shapes @ self.in_rate, rtol=1e-7, atol=1e-12):
            raise ValueError("Unbalanced face rates for a cell shape.")
        self.max_rate = float(self.loss_rate.max())
        self.dt_limit = cfl / self.max_rate
        self.out_weight = out_rate * rule.weights
        self.wall_weights = self.out_weight / (self.in_rate @ rule.weights)[:, None]

    def initial(self, right_density: float = 0.0) -> Floats:
        """At rest, T=1, with densities 1 and right_density across x/W=0.5."""
        return _initial_distribution(self.mesh.centers[:, 0], len(self.rule.weights), right_density)

    def _step_count(self, interval: float) -> int:
        if not np.isfinite(interval) or interval <= 0:
            raise ValueError("Interval must be finite and positive.")
        return ceil(interval / self.dt_limit)

    def time_step(self, interval: float = 0.05) -> float:
        """Largest uniform CFL-safe step that divides the output interval."""
        return interval / self._step_count(interval)

    def advance(self, g: Floats, interval: float) -> tuple[int, float]:
        """Advance g in place. Return the step count and integrated net influx at AH."""
        if g.shape != (len(self.mesh.volumes), len(self.rule.weights)) or g.dtype != np.float64:
            raise ValueError("Expected a float64 distribution for this mesh and velocity rule.")
        steps = self._step_count(interval)
        dt = interval / steps
        inflow = dt * self.in_rate
        retain = 1.0 - dt * self.loss_rate
        flux_in = inflow @ self.rule.weights
        flux_out = dt * self.out_weight
        scratch = np.empty_like(g)
        current, target = g, scratch
        added = 0.0
        for _ in range(steps):
            added += _step(
                current,
                target,
                self.offsets,
                self.donor,
                self.tag,
                self.kind,
                inflow,
                self.wall_weights,
                self.axis,
                self.rule.mirror,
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
