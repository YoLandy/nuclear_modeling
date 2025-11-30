import numpy as np

from .constants import Vcut, Nx, Ny, Nz


def make_grid(nx=Nx, ny=Ny, nz=Nz, vcut=Vcut):
    """
    Функция создания равномерной сетки в трехмерном пространстве

    nx, ny, nz - размеры сетки
    vcut - диапазон скоростей

    возвращает массив точек сетки в форме

    [[vx1, vy1, vz1], [vx1, vy1, vz2], ..., [vx1, vy2, vz1], [vx1, vy2, vz2],...]

    """

    axis_grid = lambda n: np.array(
        [-vcut + (i - 1 / 2) * (2 * vcut / n) for i in range(1, n + 1)]
    )

    vxs = axis_grid(nx)
    vys = axis_grid(ny)
    vzs = axis_grid(nz)

    # Создаем трехмерную сетку координат
    grid = np.meshgrid(vxs, vys, vzs, indexing="ij")

    # Преобразуем сетку в массив точек
    grid = np.stack(grid, axis=-1).reshape(-1, 3)

    return grid


def get_dotted(v, grid=make_grid()):
    return get_velocity_from_indices(get_grid_indices(v))


def get_grid_indices(v, grid=make_grid()):
    """
    Находит индексы в сетке для массива скоростей v, предполагая, что v уже из сетки.

    v - массив скоростей в форме [[v1x, v1y, v1z], [v2x, v2y, v3z],...], которые являются точками сетки
    Возвращает массив индексов в форме [[i1, j1, k1], [i2, j2, k2], ...]
    """

    # Извлекаем оси из grid
    vxs = np.unique(grid[:, 0])
    vys = np.unique(grid[:, 1])
    vzs = np.unique(grid[:, 2])

    indices = []
    for velocity in v:
        i = np.argmin(np.abs(vxs - velocity[0])) + 1
        j = np.argmin(np.abs(vys - velocity[1])) + 1
        k = np.argmin(np.abs(vzs - velocity[2])) + 1
        indices.append([i, j, k])
    return np.array(indices)


def get_velocity_from_indices(indices, grid=make_grid()):
    """
    Возвращает массив скоростей по массиву индексов.

    indices - массив индексов в форме [[i1, j1, k1], [i2, j2, k2], ...]
    grid - массив точек сетки, возвращенный make_grid

    Возвращает массив скоростей в форме [[vx1, vy1, vz1], [vx2, vy2, vz2], ...]
    """

    # Извлекаем оси из grid
    vxs = np.unique(grid[:, 0])
    vys = np.unique(grid[:, 1])
    vzs = np.unique(grid[:, 2])

    velocities = []
    for index in indices:
        if np.isnan(index).any():
            velocities.append([np.nan, np.nan, np.nan])
        else:
            index = index.astype(int)
            i, j, k = index - 1
            if any([k < 0 or k >= 20 for k in [i, j, k]]):
                velocities.append([np.nan, np.nan, np.nan])
            else:
                velocities.append([vxs[i], vys[j], vzs[k]])

    return np.array(velocities)


def get_nearest(v, grid=make_grid()):
    """
    Подгоняет массив скоростей v к сетке grid по норме разницы

    v - массив скоростей в форме [[v1x, v1y, v1z], [v2x, v2y, v3z],...]
    grid - массив скоростей в форме [[v1x, v1y, v1z], [v2x, v2y, v3z],...]
    """

    norms = np.linalg.norm(v[:, np.newaxis, :] - grid[np.newaxis, :, :], axis=2)

    # Находим индекс ближайшей точки в сетке для каждого вектора по норме
    indicies_min = np.argmin(norms, axis=1)

    return grid[indicies_min]


def get_nearest_indicies(v, Vcut=Vcut, nx=Nx, ny=Ny, nz=Nz):
    indices = []
    for velocity in v:
        vx, vy, vz = velocity
        i = int(np.round(vx / (2 * Vcut / nx) + 0.5 * nx + 0.5, decimals=0))
        j = int(np.round(vy / (2 * Vcut / ny) + 0.5 * ny + 0.5, decimals=0))
        k = int(np.round(vz / (2 * Vcut / nz) + 0.5 * nz + 0.5, decimals=0))
        indices.append([i, j, k])
    return np.array(indices)


def get_center_ind(v, Vcut=Vcut, Nx=Nx, Ny=Ny, Nz=Nz):
    indices = []
    for velocity in v:
        vx, vy, vz = velocity
        i = np.floor(vx / (2 * Vcut / Nx) + 0.5 * Nx + 0.5)
        j = np.floor(vy / (2 * Vcut / Ny) + 0.5 * Ny + 0.5)
        k = np.floor(vz / (2 * Vcut / Nz) + 0.5 * Nz + 0.5)
        indices.append([i, j, k])
    return np.array(indices).astype(int)


def calc_vel_by_ind(indices, Vcut=Vcut, Nx=Nx, Ny=Ny, Nz=Nz):
    velocities = []
    for index in indices:
        i, j, k = index
        vx = -Vcut + (i - 1 / 2) * (2 * Vcut / Nx)
        vy = -Vcut + (j - 1 / 2) * (2 * Vcut / Ny)
        vz = -Vcut + (k - 1 / 2) * (2 * Vcut / Nz)
        velocities.append([vx, vy, vz])

    return np.array(velocities)


def get_eijk():
    i_ = np.array([0, 1])
    eijk = np.array(np.meshgrid(i_, i_, i_)).reshape(3, -1).T
    return eijk


def check_indicies_funcs(grid=make_grid()):
    for v in grid:
        assert (
            v == get_velocity_from_indices(get_grid_indices(np.array([v])))[0]
        ).all()


def check_nearest_funcs(grid, eta_nearests, eta_nearests_1, vouts, vouts1):
    for i in range(len(eta_nearests)):
        vout = vouts[i]
        vout1 = vouts1[i]

        vnearind = get_velocity_from_indices(np.array([eta_nearests[i]]))
        vnear1ind = get_velocity_from_indices(np.array([eta_nearests_1[i]]))

        vnear = get_nearest(np.array([vout]), grid)
        vnear1 = get_nearest(np.array([vout1]), grid)

        assert np.linalg.norm(vnear + vnear1 - vout - vout1) < 1e-13
        assert np.linalg.norm(vnearind + vnear1ind - vout - vout1) < 1e-13


def estimate_cell_volume(grid: np.ndarray) -> float:
    """
    Calcs cell volume of grid. It's like prod of means of abs dV by axis

    grid: np.ndarray, shape (N, 3)
    return: float, dVx*dVy*dVz - cell volume
    """
    unique_coords = [np.unique(grid[:, i]) for i in range(3)]
    if any(len(u) < 2 for u in unique_coords):
        return None
    diffs = [np.mean(np.abs(np.diff(u))) for u in unique_coords]
    return np.prod(diffs)
