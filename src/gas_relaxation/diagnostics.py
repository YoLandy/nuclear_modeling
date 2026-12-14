"""Observable moments of a distribution on the momentum grid."""

from dataclasses import dataclass

import numpy as np

from .model import Distribution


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
