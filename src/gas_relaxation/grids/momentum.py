"""Uniform Cartesian momentum grids and cell-centred quadrature."""

from dataclasses import dataclass
from math import isfinite, prod
from numbers import Integral

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class GridSpec:
    shape: tuple[int, int, int]
    cutoff: float

    def __post_init__(self) -> None:
        if len(self.shape) != 3 or any(not isinstance(n, Integral) or n < 3 for n in self.shape):
            raise ValueError("Each momentum axis needs at least three nodes for the stencil.")
        if not isfinite(self.cutoff) or self.cutoff <= 0:
            raise ValueError("Momentum cutoff must be positive and finite.")


@dataclass(frozen=True, slots=True)
class MomentumGrid:
    spec: GridSpec
    spacing: Floats
    points: Floats

    @classmethod
    def from_spec(cls, spec: GridSpec) -> "MomentumGrid":
        spacing = 2 * spec.cutoff / np.asarray(spec.shape, dtype=np.float64)
        axes = [(np.arange(n) + 0.5) * dp - spec.cutoff for n, dp in zip(spec.shape, spacing)]
        points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        return cls(spec, spacing, points)

    @property
    def cell_volume(self) -> float:
        return prod(self.spacing)
