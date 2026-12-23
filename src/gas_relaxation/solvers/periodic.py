"""Collisionless single-species transport on a uniform periodic line."""

from dataclasses import dataclass
from math import ceil, isfinite
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from ..diagnostics import moments
from ..grids.momentum import Floats, MomentumGrid
from ..model import Distribution, Species
from ..transport.tvd import advance_tvd
from ..transport.upwind import advance_upwind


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
        advance = advance_upwind
    elif scheme == "tvd":
        advance = advance_tvd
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
