from .filters import filter_by_norm_mask
from .grid_operations import estimate_cell_volume, get_grid_indices
from . import constants
import numpy as np


def function_grid(grid: np.ndarray, function: callable) -> np.ndarray:
    fs = function(grid)
    mask = filter_by_norm_mask(grid)
    fs[~mask] = 0
    dV = estimate_cell_volume(grid)
    fs_scaled = fs / (np.sum(fs) * dV)
    return fs_scaled


def get_flat_index(indices, nx=constants.Nx, ny=constants.Ny, nz=constants.Nz):
    """
    Преобразует индексы [i, j, k] в линейный индекс в плоском массиве grid.

    indices - массив индексов в форме [[i1, j1, k1], [i2, j2, k2], ...]
    nx, ny, nz - размеры сетки

    возвращает массив линейных индексов [idx1, idx2, ...]
    """
    i = indices[:, 0] - 1  # переводим в 0-based индекс
    j = indices[:, 1] - 1
    k = indices[:, 2] - 1

    flat_indices = i * (ny * nz) + j * nz + k
    return flat_indices


import numpy as np


def calc_sigma_vectorized(
    f_mus, f_lambdas, f_mus_s, f_lambdas_s, f_alphas, f_betas, rs, vin, vin1
):
    """
    Calcs sigmas
    """

    mask = (f_lambdas * f_mus) > 1e-13

    ratios = (f_lambdas_s * f_mus_s) / (f_lambdas * f_mus)
    powered = np.power(ratios, rs)
    first_part = f_lambdas * f_mus * powered - (f_alphas * f_betas)

    v_diffs = vin1 - vin
    norms = np.linalg.norm(v_diffs, axis=1)

    sigmas = np.where(mask, first_part * norms, 0)

    return sigmas


def calc_sigma(f_grid, mus, lambdas, s, r, velocities, velocities1):
    alphas = get_grid_indices(velocities)
    betas = get_grid_indices(velocities1)
    f_mus = f_grid[get_flat_index(mus)]
    f_lambdas = f_grid[get_flat_index(lambdas)]
    f_alphas = f_grid[get_flat_index(alphas)]
    f_bethas = f_grid[get_flat_index(betas)]
    f_mus_s = f_grid[get_flat_index(mus - s)]
    f_lambdas_s = f_grid[get_flat_index(lambdas + s)]

    return calc_sigma_vectorized(
        f_mus,
        f_lambdas,
        f_mus_s,
        f_lambdas_s,
        f_alphas,
        f_bethas,
        r,
        velocities,
        velocities1,
    )


def update_arr_all_elements(func, l, m, s, r, C, v, v1):
    """
    Vectorized version of update_arr_elem that applies updates to all elements of func

    Parameters:
    func - numpy array to update
    l, m, s, r, a, b - arrays of indices (should be broadcastable to same shape)
    C - constant
    """
    # Calculate sigma for all elements
    func = func.copy()
    sigmas = calc_sigma(func, m, l, s, r, v, v1)
    a = get_flat_index(get_grid_indices(v))
    b = get_flat_index(get_grid_indices(v1))
    m_s = get_flat_index(m - s)
    l_s = get_flat_index(l + s)
    m = get_flat_index(m)
    l = get_flat_index(l)

    for i in range(len(a)):
        a_i = a[i]
        b_i = b[i]
        l_i = l[i]
        m_i = m[i]
        ls_i = l_s[i]
        ms_i = m_s[i]
        r_i = r[i]
        sigma = sigmas[i]
        delta_a = C * sigma
        delta_b = C * sigma
        delta_l = -(1 - r_i) * C * sigma
        delta_m = -(1 - r_i) * C * sigma
        delta_ls = -r_i * C * sigma
        delta_ms = -r_i * C * sigma

        if (
            func[a_i] + delta_a > 0
            and func[b_i] + delta_b > 0
            and func[l_i] + delta_l > 0
            and func[m_i] + delta_m > 0
            and func[ls_i] + delta_ls > 0
            and func[ms_i] + delta_ms > 0
        ):
            func[a_i] += delta_a
            func[b_i] += delta_b
            func[m_i] += delta_m
            func[l_i] += delta_l
            func[ls_i] += delta_ls
            func[ms_i] += delta_ms

    return func
