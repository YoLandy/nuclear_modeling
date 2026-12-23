"""Macroscopic observables from momentum distributions and normalized channel fields."""

from dataclasses import dataclass
from math import fsum

import numpy as np

from .grids.momentum import MomentumGrid
from .model import Distribution, Floats


@dataclass(frozen=True, slots=True)
class Moments:
    concentration: float
    momentum: tuple[float, float, float]
    energy: float
    h: float


def moments(state: Distribution) -> Moments:
    points, f = state.grid.points, state.values
    volume = state.grid.cell_volume
    p = np.sum(f[:, None] * points, axis=0) * volume
    p2 = np.einsum("ij,ij->i", points, points)
    energy = float(volume * np.sum(f * p2) / (2 * state.species.mass))
    positive = f[f > 0]
    h = float(volume * np.sum(positive * np.log(positive)))
    return Moments(float(volume * f.sum()), (float(p[0]), float(p[1]), float(p[2])), energy, h)


@dataclass(frozen=True)
class ChannelFields:
    density: Floats
    velocity: Floats
    temperature: Floats


def particle_number(volumes: Floats, density: Floats) -> float:
    """Integrate density with the same accuracy for strided and contiguous fields."""
    return fsum(volumes * density)


def channel_moments(g: Floats, grid: MomentumGrid, weights: Floats) -> ChannelFields:
    """Number density, mean velocity and temperature for m=k_B=1.

    In vacuum neither velocity nor temperature is defined.
    """
    n = g @ weights
    v = grid.points
    means = g @ (weights[:, None] * np.column_stack((v, (v * v).sum(axis=1))))
    vacuum = n == 0
    means[vacuum] = np.nan
    means /= np.where(vacuum, 1.0, n)[:, None]
    u = means[:, :3]
    temperature = (means[:, 3] - (u * u).sum(axis=1)) / 3.0
    return ChannelFields(n, u, temperature)
