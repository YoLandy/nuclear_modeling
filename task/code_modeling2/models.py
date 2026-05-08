from dataclasses import dataclass, fields, is_dataclass, replace

import numpy as np


class Maskable:
    def apply_mask(self, mask: np.ndarray):
        updates = {}

        for f in fields(self):  # type: ignore
            value = getattr(self, f.name)

            # 1. numpy массивы
            if isinstance(value, np.ndarray):
                if value.ndim > 0 and value.shape[0] == mask.shape[0]:
                    updates[f.name] = value[mask]
                else:
                    updates[f.name] = value  # не трогаем

            # 2. вложенные dataclass
            elif is_dataclass(value):
                if hasattr(value, "apply_mask"):
                    updates[f.name] = value.apply_mask(mask)  # type: ignore
                else:
                    updates[f.name] = value

            # 3. всё остальное (mass, grid и т.д.)
            else:
                updates[f.name] = value

        return replace(self, **updates)  # type: ignore


@dataclass
class MomentumGrid:
    grid: np.ndarray  # (Nx, Ny, Nz, 3)

    def __post_init__(self):
        if self.grid.ndim != 4 or self.grid.shape[-1] != 3:
            raise ValueError("Grid must be (Nx, Ny, Nz, 3)")

        self.Nx, self.Ny, self.Nz, _ = self.grid.shape

    def to_velocity_grid(self, mass: float) -> "VelocityGrid":
        return VelocityGrid(self, mass)

    def estimate_cell_volume(self) -> float:
        Nx, Ny, Nz, _ = self.grid.shape

        # берем шаги по каждой оси
        dx = self.grid[1, 0, 0, 0] - self.grid[0, 0, 0, 0]
        dy = self.grid[0, 1, 0, 1] - self.grid[0, 0, 0, 1]
        dz = self.grid[0, 0, 1, 2] - self.grid[0, 0, 0, 2]

        return abs(dx * dy * dz)


@dataclass
class VelocityGrid:
    momentum_grid: MomentumGrid
    mass: float

    @property
    def grid(self) -> np.ndarray:
        return self.momentum_grid.grid / self.mass


@dataclass
class MomentumIndexes(Maskable):
    momentum_grid: MomentumGrid
    indexes: np.ndarray

    @property
    def momentum_values(self) -> np.ndarray:
        ix = self.indexes[:, 0]
        iy = self.indexes[:, 1]
        iz = self.indexes[:, 2]
        return self.momentum_grid.grid[ix, iy, iz]


@dataclass
class VelocityIndexes(Maskable):
    velocity_grid: VelocityGrid
    indexes: np.ndarray

    @property
    def velocity_values(self) -> np.ndarray:
        ix = self.indexes[:, 0]
        iy = self.indexes[:, 1]
        iz = self.indexes[:, 2]
        return self.velocity_grid.grid[ix, iy, iz]


@dataclass
class Dots(Maskable):
    momentum_indexes: MomentumIndexes
    mass: float

    @property
    def velocity_indexes(self) -> VelocityIndexes:
        return VelocityIndexes(
            VelocityGrid(self.momentum_indexes.momentum_grid, self.mass),
            self.momentum_indexes.indexes,
        )


@dataclass
class Collisions(Maskable):
    dots_a: Dots
    dots_b: Dots
    thetas: np.ndarray
    eps: np.ndarray


@dataclass
class ProjectionStencil:
    momentum_grid: MomentumGrid

    # (N, 3)
    center_idx: np.ndarray

    # (N, 3) векторочки s которые указывают из 0 в не квантизированный p
    s: np.ndarray

    # (N, 5, 3) 0 i j k 5
    stencil_idx: np.ndarray

    # (N, 5)
    weights: np.ndarray | None = None

    def __post_init__(self):
        # если веса не заданы — создаём нули
        if self.weights is None:
            n = self.s.shape[0]
            self.weights = np.zeros((n, 5), dtype=self.s.dtype)

    @property
    def stencil_momenta(self) -> np.ndarray:
        g = self.momentum_grid.grid
        idx = self.stencil_idx
        return g[idx[..., 0], idx[..., 1], idx[..., 2]]

    def apply_mask(self, mask: np.ndarray) -> "ProjectionStencil":
        return ProjectionStencil(
            momentum_grid=self.momentum_grid,
            center_idx=self.center_idx[mask],
            s=self.s[mask],
            stencil_idx=self.stencil_idx[mask],
        )


@dataclass
class DistributionFunction:
    momentum_grid: MomentumGrid
    mass: float
    f_grid: np.ndarray  # (Nx,Ny,Nz)

    @property
    def velocity_grid(self) -> np.ndarray:
        return self.momentum_grid.grid / self.mass

    def normalize(self):
        dV = self.momentum_grid.estimate_cell_volume()
        self.f_grid /= np.sum(self.f_grid) * dV

    def apply_mask(self, mask: np.ndarray) -> "DistributionFunction":
        return DistributionFunction(
            momentum_grid=self.momentum_grid,
            mass=self.mass,
            f_grid=self.f_grid[mask],
        )

    def get_by_indicies(self, indices: MomentumIndexes) -> np.ndarray:
        ix = indices.indexes[:, 0]
        iy = indices.indexes[:, 1]
        iz = indices.indexes[:, 2]

        return self.f_grid[ix, iy, iz]

    def get_values_for_stencil_index(self, stencil_idx: np.ndarray) -> np.ndarray:
        """
        stencil_idx: (N, 5, 3)
        return: (N, 5)
        """

        ix = stencil_idx[..., 0]
        iy = stencil_idx[..., 1]
        iz = stencil_idx[..., 2]

        return self.f_grid[ix, iy, iz]


@dataclass
class GasExperiment:
    gas_a: Gas
    gas_b: Gas


@dataclass
class Gas:
    label: str
    grid_params: GridParams
    gas_params: GasParams


@dataclass
class GridParams:
    Nx: int
    Ny: int
    Nz: int
    Pcut: float


@dataclass
class GasParams:
    mass: float
    concentration: float
    T: float
    xshift_u: float
