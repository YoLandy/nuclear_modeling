import numpy as np
from numba import jit


@jit(nopython=True)
def get_ys_numpy_vectorized(p):
    """
     Создает массив ys с результатами H_numpy для разных z, более эффективная реализация.

    Args:
        p (int): Параметр.

    Returns:
        numpy.ndarray: Массив ys.
    """
    z_values = np.arange(1, (p + 1) // 2)
    k = np.arange(1, (p + 1) // 2)
    zs = np.stack([z_values, z_values**2, z_values**3], axis=1)  # (len(z), 3)

    fractions = np.mod(zs[:, :, np.newaxis] * k, p) / p  # (len(z),3,len(k))
    part = np.prod((1 - 2 * fractions) ** 2, axis=1)  # (len(z), len(k))
    return np.sum(part, axis=1)  # (len(z))


get_ys_numpy_vectorized(2)
