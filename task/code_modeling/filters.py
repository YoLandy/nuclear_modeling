import numpy as np

from .constants import Vcut


def filter_velocities_by_rel(vel, vel_1):
    """
    Функция которая возращает маску для скоростей, относительная скорость которых 0
    """
    indexes = np.where(np.linalg.norm(vel - vel_1, axis=1) < 1e-13)[0]

    mask = np.ones(len(vel), dtype=bool)
    mask[indexes] = False
    return mask


def filter_3d_velocities_by_magnitude_single_array(velocities, max_magnitude):
    """
    Фильтрует единый массив трехмерных скоростей, удаляя векторы,
    модуль которых больше max_magnitude.
    """
    magnitudes = np.linalg.norm(velocities, axis=1)
    filtered_velocities = velocities[magnitudes <= max_magnitude]
    return filtered_velocities


def filter_by_norm_mask(velocities, Vcut=Vcut):
    indicies = np.where(np.linalg.norm(velocities, axis=1) > Vcut)[0]
    mask = np.ones(len(velocities), dtype=bool)
    mask[indicies] = False
    return mask
