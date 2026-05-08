import numpy as np
from code_modeling2.models import Collisions, Dots, MomentumGrid, MomentumIndexes
from numba import njit

from .constants import Pcut


def generate_random_collisions(
    mass1: float,
    mass2: float,
    momentum_grid1: MomentumGrid,
    momentum_grid2: MomentumGrid,
    N: int,
    Pcut1: float,
    Pcut2: float,
    raise_on_empty=True,
) -> Collisions:
    p1 = random_grid_sample(
        momentum_grid=momentum_grid1, N=N, Pcut=Pcut1, raise_on_empty=True
    )
    p2 = random_grid_sample(
        momentum_grid=momentum_grid2, N=N, Pcut=Pcut2, raise_on_empty=True
    )

    dots_input = Dots(momentum_indexes=p1, mass=mass1)
    dots_output = Dots(momentum_indexes=p2, mass=mass2)

    dots0, dots1, M = filter_by_rel_velocity(dots_input, dots_output, Pcut1, Pcut2)

    bs = np.random.uniform(0, 1, size=M)
    eps = np.random.uniform(0, 2 * np.pi, size=M)

    return Collisions(dots_a=dots0, dots_b=dots1, thetas=np.arccos(bs), eps=eps)


def filter_by_rel_velocity(dots0: Dots, dots1: Dots, pcut1, pcut2):
    p0 = dots0.momentum_indexes.momentum_values
    p1 = dots1.momentum_indexes.momentum_values

    rel = p1 - p0
    mask = (rel**2).sum(axis=-1) < pcut1**2

    dots0 = Dots(
        momentum_indexes=MomentumIndexes(
            momentum_grid=dots0.momentum_indexes.momentum_grid,
            indexes=dots0.momentum_indexes.indexes[mask],
        ),
        mass=dots0.mass,
    )

    dots1 = Dots(
        momentum_indexes=MomentumIndexes(
            momentum_grid=dots1.momentum_indexes.momentum_grid,
            indexes=dots1.momentum_indexes.indexes[mask],
        ),
        mass=dots1.mass,
    )
    return dots0, dots1, mask.sum()


def random_grid_sample(
    momentum_grid: MomentumGrid, N: int, Pcut: float, raise_on_empty=True
) -> MomentumIndexes:
    """
    Быстрый sampling узлов сетки с условием |p| < Pcut (через numba)
    """

    valid_idx = _compute_valid_indices(momentum_grid.grid, Pcut)
    sampled_idx = _sample_indices(valid_idx, N)

    if not len(sampled_idx) and raise_on_empty:
        raise ValueError("Sampling error, output sample is empty")

    return MomentumIndexes(
        momentum_grid=momentum_grid,
        indexes=sampled_idx,
    )


@njit
def _compute_valid_indices(grid, Pcut):
    Nx, Ny, Nz, _ = grid.shape

    # сначала считаем сколько точек подходит
    count = 0
    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):
                p0 = grid[i, j, k, 0]
                p1 = grid[i, j, k, 1]
                p2 = grid[i, j, k, 2]

                norm = (p0 * p0 + p1 * p1 + p2 * p2) ** 0.5
                if norm < Pcut:
                    count += 1

    # аллоцируем массив
    valid = np.empty((count, 3), dtype=np.int64)

    # заполняем
    idx = 0
    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):
                p0 = grid[i, j, k, 0]
                p1 = grid[i, j, k, 1]
                p2 = grid[i, j, k, 2]

                norm = (p0 * p0 + p1 * p1 + p2 * p2) ** 0.5
                if norm < Pcut:
                    valid[idx, 0] = i
                    valid[idx, 1] = j
                    valid[idx, 2] = k
                    idx += 1

    return valid


@njit
def _sample_indices(valid_idx, N):
    M = valid_idx.shape[0]
    out = np.empty((N, 3), dtype=np.int64)

    for i in range(N):
        r = np.random.randint(0, M)
        out[i, 0] = valid_idx[r, 0]
        out[i, 1] = valid_idx[r, 1]
        out[i, 2] = valid_idx[r, 2]

    return out
