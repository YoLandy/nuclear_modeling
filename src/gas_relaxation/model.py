"""Parameters and values for the homogeneous gas problem."""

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
class Species:
    mass: float
    concentration: float
    temperature: float
    drift_x: float
    grid: GridSpec
    symmetric_peaks: bool = False

    def __post_init__(self) -> None:
        if not all(isfinite(v) for v in (self.mass, self.concentration, self.temperature, self.drift_x)):
            raise ValueError("Species parameters must be finite.")
        if self.mass <= 0 or self.temperature <= 0 or self.concentration < 0:
            raise ValueError("Mass and temperature must be positive and concentration nonnegative.")


DEFAULT_A = Species(1.0, 1 / 3, 0.9, -1.0, GridSpec((24, 24, 24), 3.38))
DEFAULT_B = Species(2.0, 2 / 3, 1.1, 0.5, GridSpec((24, 24, 24), 4.32))


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    species_a: Species = DEFAULT_A
    species_b: Species = DEFAULT_B
    steps: int = 200
    samples: int = 100_000
    dt: float = 1e-4
    record_every: int = 10
    seed: int | None = 0
    include_self_collisions: bool = False

    def __post_init__(self) -> None:
        for name, value, minimum in (
            ("steps", self.steps, 0), ("samples", self.samples, 1),
            ("record_every", self.record_every, 1),
        ):
            if not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}.")
        if not isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be positive and finite.")
        if self.seed is not None and (not isinstance(self.seed, Integral) or self.seed < 0):
            raise ValueError("seed must be a nonnegative integer or None.")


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


@dataclass(slots=True)
class Distribution:
    species: Species
    grid: MomentumGrid
    values: Floats

    @classmethod
    def maxwellian(cls, species: Species) -> "Distribution":
        grid = MomentumGrid.from_spec(species.grid)
        shifted = grid.points.copy()
        momentum_shift = species.mass * species.drift_x
        factor = -1 / (2 * species.mass * species.temperature)
        shifted[:, 0] -= momentum_shift
        log_values = factor * np.einsum("ij,ij->i", shifted, shifted)
        if species.symmetric_peaks:
            shifted[:, 0] += 2 * momentum_shift
            other_peak = factor * np.einsum("ij,ij->i", shifted, shifted)
            log_values = np.logaddexp(log_values, other_peak)
        values = np.exp(log_values - log_values.max())
        values *= species.concentration / (values.sum() * grid.cell_volume)
        return cls(species, grid, values)
