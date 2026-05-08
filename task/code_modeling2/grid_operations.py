from typing import Tuple

import numpy as np
from code_modeling2.models import (
    GridParams,
    MomentumGrid,
    MomentumIndexes,
    ProjectionStencil,
)
from numba import njit

from .constants import Nx, Ny, Nz, Pcut


def make_momentum_grid(grid_params: GridParams) -> MomentumGrid:
    """makes full grid

    Args:
       GridParams.

    Returns:
        MomentumGrid: _description_
    """
    grid = make_grid(grid_params.Nx, grid_params.Ny, grid_params.Nz, grid_params.Pcut)
    return MomentumGrid(grid=grid)


@njit
def make_grid(nx, ny, nz, vcut):
    dx = 2.0 * vcut / nx
    dy = 2.0 * vcut / ny
    dz = 2.0 * vcut / nz

    grid = np.empty((nx, ny, nz, 3), dtype=np.float64)

    for i in range(nx):
        vx = -vcut + (i + 0.5) * dx
        for j in range(ny):
            vy = -vcut + (j + 0.5) * dy
            for k in range(nz):
                vz = -vcut + (k + 0.5) * dz

                grid[i, j, k, 0] = vx
                grid[i, j, k, 1] = vy
                grid[i, j, k, 2] = vz

    return grid


def get_nearest_cells_to_grid(
    moments: np.ndarray,
    momentum_grid: MomentumGrid,
) -> Tuple[MomentumIndexes, np.ndarray]:
    """returns nearest cells to moments

    Args:
        moments (np.ndarray): shape (N, 3)
        momentum_grid (MomentumGrid): grid momentum

    Returns:
        Tuple[MomentumIndexes, np.ndarray]: MomentumIndexes and mask with false at not at grid cells
    """

    grid = momentum_grid.grid
    Nx, Ny, Nz, _ = grid.shape

    dp = grid[1, 0, 0, 0] - grid[0, 0, 0, 0]

    cx = Nx / 2.0
    cy = Ny / 2.0
    cz = Nz / 2.0

    idx, mask = _momenta_to_indices_with_mask_numba(moments, dp, cx, cy, cz, Nx, Ny, Nz)

    result = MomentumIndexes(momentum_grid=momentum_grid, indexes=idx)

    return result.apply_mask(mask), mask


@njit
def _momenta_to_indices_with_mask_numba(moments, dp, cx, cy, cz, Nx, Ny, Nz):
    n = moments.shape[0]

    idx = np.empty((n, 3), dtype=np.int64)
    mask = np.zeros(n, dtype=np.bool_)

    # границы сетки
    xmin = (-cx) * dp
    xmax = (Nx - cx) * dp

    ymin = (-cy) * dp
    ymax = (Ny - cy) * dp

    zmin = (-cz) * dp
    zmax = (Nz - cz) * dp

    for i in range(n):
        px = moments[i, 0]
        py = moments[i, 1]
        pz = moments[i, 2]

        # проверка: внутри ли сетки
        if (
            px < xmin
            or px >= xmax
            or py < ymin
            or py >= ymax
            or pz < zmin
            or pz >= zmax
        ):
            mask[i] = False
            continue

        # nearest node
        ix = int(np.floor(px / dp + cx + 0.5))
        iy = int(np.floor(py / dp + cy + 0.5))
        iz = int(np.floor(pz / dp + cz + 0.5))

        idx[i, 0] = ix
        idx[i, 1] = iy
        idx[i, 2] = iz

        mask[i] = True

    return idx, mask


def get_s_and_stencil(
    moments: np.ndarray, momentum_indexes: MomentumIndexes
) -> Tuple[ProjectionStencil, np.ndarray]:
    """gets s = (p - p_grid) / dp and {0, i, j, k, 5} for moments

    Args:
        moments (np.ndarray): continuous moments
        momentum_indexes (MomentumIndexes): nearests nodes

    Returns:
        ProjectionStencil, np.ndarray: projection stencil and mask for valid points
    """
    grid = momentum_indexes.momentum_grid.grid
    Nx, Ny, Nz, _ = grid.shape

    dp = grid[1, 0, 0, 0] - grid[0, 0, 0, 0]

    cx = Nx / 2.0
    cy = Ny / 2.0
    cz = Nz / 2.0

    s, stencil, mask = compute_s_stencil_and_mask_numba(
        moments,
        momentum_indexes.indexes,
        grid,
        Nx,
        Ny,
        Nz,
    )

    return (
        ProjectionStencil(
            momentum_grid=momentum_indexes.momentum_grid,
            center_idx=momentum_indexes.indexes,
            s=s,
            stencil_idx=stencil,
        ),
        mask,
    )


@njit
def compute_s_stencil_and_mask_numba(moments, idx, grid, Nx, Ny, Nz):
    n = moments.shape[0]

    s = np.empty((n, 3))
    stencil = np.empty((n, 5, 3), dtype=np.int64)
    mask = np.ones(n, dtype=np.bool_)

    dp = grid[1, 0, 0, 0] - grid[0, 0, 0, 0]

    for i in range(n):
        ix, iy, iz = idx[i]

        # восстановили p_grid
        px, py, pz = grid[ix, iy, iz]

        # --- s
        sx = (moments[i, 0] - px) / dp
        sy = (moments[i, 1] - py) / dp
        sz = (moments[i, 2] - pz) / dp

        s[i, 0] = sx
        s[i, 1] = sy
        s[i, 2] = sz

        # sign
        sign_x = 1 if sx >= 0 else -1
        sign_y = 1 if sy >= 0 else -1
        sign_z = 1 if sz >= 0 else -1

        # stencil точки
        pts = (
            (ix, iy, iz),
            (ix + sign_x, iy, iz),
            (ix, iy + sign_y, iz),
            (ix, iy, iz + sign_z),
            (ix - sign_x, iy - sign_y, iz - sign_z),
        )

        valid = True

        for j in range(5):
            x, y, z = pts[j]

            # проверка границ
            if x < 0 or x >= Nx or y < 0 or y >= Ny or z < 0 or z >= Nz:
                valid = False

            stencil[i, j, 0] = x
            stencil[i, j, 1] = y
            stencil[i, j, 2] = z

        mask[i] = valid

    return s, stencil, mask
