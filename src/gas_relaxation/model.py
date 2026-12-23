"""Gas parameters, local distributions and normalized spatial distributions."""

from dataclasses import dataclass
from math import isfinite
from numbers import Integral

import numpy as np

from .grids.channel import ChannelMesh
from .grids.momentum import Floats, GridSpec, MomentumGrid


@dataclass(frozen=True, slots=True)
class Species:
    mass: float
    concentration: float
    temperature: float
    drift_x: float
    grid: GridSpec
    symmetric_peaks: bool = False

    def __post_init__(self) -> None:
        if not all(
            isfinite(v) for v in (self.mass, self.concentration, self.temperature, self.drift_x)
        ):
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
            ("steps", self.steps, 0),
            ("samples", self.samples, 1),
            ("record_every", self.record_every, 1),
        ):
            if not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}.")
        if not isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be positive and finite.")
        if self.seed is not None and (not isinstance(self.seed, Integral) or self.seed < 0):
            raise ValueError("seed must be a nonnegative integer or None.")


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

    def validate_reference(self) -> None:
        """Check that this distribution can be used as the divisor in g = f / M."""
        m = self.values
        if m.shape != (len(self.grid.points),) or not np.isfinite(m).all() or np.any(m <= 0):
            raise ValueError("Expected a finite, positive reference at every momentum node.")


@dataclass(slots=True)
class SpatialDistribution:
    """Full channel state with one row of g = f / M per mesh cell.

    All cells share the reference Maxwellian M and its momentum grid.
    Only a requested cell is converted to a local distribution.
    """

    mesh: ChannelMesh
    reference: Distribution
    g: Floats

    def __post_init__(self) -> None:
        self.reference.validate_reference()
        size = len(self.reference.grid.points)
        if self.g.shape != (len(self.mesh.volumes), size) or self.g.dtype != np.float64:
            raise ValueError("Expected a float64 array with one row per cell and column per node.")
        if not self.g.flags.writeable:
            raise ValueError("The normalized distribution must be writable.")

    def _row(self, i: int) -> Floats:
        if not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < len(self.g):
            raise IndexError("Invalid spatial cell index.")
        return self.g[i]

    def cell(self, i: int) -> Distribution:
        """Return independent f values. Use moments() for the actual local gas state."""
        ref = self.reference
        return Distribution(ref.species, ref.grid, self._row(i) * ref.values)

    def update_cell(self, i: int, local: Distribution) -> None:
        """Replace one row by f / M after checking that the local state is compatible."""
        row = self._row(i)
        ref = self.reference
        if local.species.mass != ref.species.mass:
            raise ValueError("Incompatible particle mass.")
        if local.grid is not ref.grid and (
            local.grid.spec != ref.grid.spec
            or not np.array_equal(local.grid.points, ref.grid.points)
            or not np.array_equal(local.grid.spacing, ref.grid.spacing)
        ):
            raise ValueError("Incompatible momentum grid.")
        if local.values.shape != row.shape or local.values.dtype != np.float64:
            raise ValueError("Expected one float64 value per momentum node.")
        with np.errstate(over="ignore"):
            normalized = local.values / ref.values
        if not np.isfinite(normalized).all() or np.any(normalized < 0):
            raise ValueError("The normalized distribution must be finite and nonnegative.")
        row[:] = normalized
