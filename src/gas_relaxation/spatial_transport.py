"""Collisionless single-species transport on a uniform periodic line."""

from dataclasses import dataclass
from math import ceil, isfinite
from typing import Literal

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from .diagnostics import moments
from .model import Distribution, Floats, MomentumGrid, Species


@dataclass(frozen=True, slots=True)
class TransportSnapshot:
    time: float
    density: Floats
    particle_number: float
    momentum: tuple[float, float, float]
    energy: float
    minimum_distribution: float


@dataclass(frozen=True, slots=True)
class PeriodicTransportResult:
    x: Floats
    dx: float
    momentum_grid: MomentumGrid
    final_distribution: Floats
    snapshots: tuple[TransportSnapshot, ...]


@njit(cache=True)
def _advance_periodic(values, scratch, courant, steps):
    """First-order upwind. Return the current and spare arrays after alternating buffers."""
    nx, n_momenta = values.shape
    from_left = np.maximum(courant, 0.0)
    from_right = np.maximum(-courant, 0.0)
    retained = 1.0 - np.abs(courant)

    for _ in range(steps):
        for i in range(nx):
            left = nx - 1 if i == 0 else i - 1
            right = 0 if i == nx - 1 else i + 1
            for p in range(n_momenta):
                scratch[i, p] = (
                    retained[p] * values[i, p]
                    + from_left[p] * values[left, p]
                    + from_right[p] * values[right, p]
                )
        values, scratch = scratch, values

    return values, scratch


@njit(cache=True, inline="always")
def _minmod(left_difference, right_difference):
    if left_difference > 0 and right_difference > 0:
        return min(left_difference, right_difference)
    if left_difference < 0 and right_difference < 0:
        return max(left_difference, right_difference)
    return 0.0


@njit(cache=True)
def _advance_tvd(values, scratch, courant, steps):
    """Advance with minmod-limited slopes and a shared flux at each face."""
    nx, n_momenta = values.shape
    flux = np.empty_like(values)
    half_remaining = 0.5 * (1.0 - np.abs(courant))

    for _ in range(steps):
        for i in range(nx):
            left = nx - 1 if i == 0 else i - 1
            right = 0 if i == nx - 1 else i + 1
            for p in range(n_momenta):
                centre = values[i, p]
                slope = _minmod(centre - values[left, p], values[right, p] - centre)
                correction = half_remaining[p] * slope
                # Each velocity uses the face downstream of its donor cell.
                if courant[p] >= 0:
                    flux[i, p] = courant[p] * (centre + correction)
                else:
                    flux[left, p] = courant[p] * (centre - correction)

        for i in range(nx):
            left = nx - 1 if i == 0 else i - 1
            for p in range(n_momenta):
                scratch[i, p] = values[i, p] - (flux[i, p] - flux[left, p])
        values, scratch = scratch, values

    return values, scratch


def solve_periodic_transport(
    species: Species,
    density_scale: ArrayLike,
    *,
    length: float,
    times: ArrayLike,
    cfl: float = 0.85,
    scheme: Literal["upwind", "tvd"] = "upwind",
) -> PeriodicTransportResult:
    """Evolve a Maxwellian with a cellwise density multiplier and no collisions.

    The initial concentration in cell i is density_scale[i] times the
    concentration of species. The cell averages are stored as f[x, p].
    Requested snapshot times must start at zero and increase strictly.
    The TVD option uses second-order reconstruction with a minmod limiter.
    """
    scales = np.asarray(density_scale, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    if scales.ndim != 1 or len(scales) < 2 or not np.isfinite(scales).all() or np.any(scales < 0):
        raise ValueError(
            "density_scale must contain at least two nonnegative finite cell averages."
        )
    if (
        times.ndim != 1
        or not len(times)
        or times[0] != 0
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("times must be a strictly increasing sequence starting at zero.")
    if not isfinite(length) or length <= 0:
        raise ValueError("length must be positive and finite.")
    if not 0 < cfl <= 1:
        raise ValueError("cfl must be in (0, 1].")
    if scheme == "upwind":
        advance = _advance_periodic
    elif scheme == "tvd":
        advance = _advance_tvd
    else:
        raise ValueError("scheme must be 'upwind' or 'tvd'.")

    thermal = Distribution.maxwellian(species)
    grid = thermal.grid
    vx = grid.points[:, 0] / species.mass
    dx = length / len(scales)
    x = (np.arange(len(scales)) + 0.5) * dx
    speed = float(np.max(np.abs(vx)))
    if not np.isfinite(vx).all() or dx <= 0:
        raise ValueError("Velocity and spatial spacing must be finite and representable.")

    values = scales[:, None] * thermal.values[None, :]
    scratch = np.empty_like(values)
    snapshots = []
    previous_time = 0.0

    for time in times:
        interval = time - previous_time
        if interval:
            steps = max(1, ceil((interval / dx) * (speed / cfl)))
            # Clamp only the possible rounding overshoot at CFL = 1.
            courant = np.clip(vx * ((interval / steps) / dx), -1.0, 1.0)
            values, scratch = advance(values, scratch, courant, steps)
        density = values.sum(axis=1) * grid.cell_volume
        total = moments(Distribution(species, grid, values.sum(axis=0) * dx))
        snapshots.append(
            TransportSnapshot(
                time=float(time),
                density=density,
                particle_number=total.concentration,
                momentum=total.momentum,
                energy=total.energy,
                minimum_distribution=float(values.min()),
            )
        )
        previous_time = time

    return PeriodicTransportResult(x, dx, grid, values, tuple(snapshots))
