"""Second-order TVD transport with minmod reconstruction on a periodic line."""

import numpy as np
from numba import njit


@njit(cache=True, inline="always")
def _minmod(left_difference, right_difference):
    if left_difference > 0 and right_difference > 0:
        return min(left_difference, right_difference)
    if left_difference < 0 and right_difference < 0:
        return max(left_difference, right_difference)
    return 0.0


@njit(cache=True)
def advance_tvd(values, scratch, courant, steps):
    """Advance with minmod-limited slopes and a shared flux at each face."""
    nx, n_momenta = values.shape
    flux = np.empty_like(values)
    half_remaining = 0.5 * (1.0 - np.abs(courant))

    for _ in range(steps):
        for i in range(nx):
            left = nx - 1 if i == 0 else i - 1
            right = 0 if i == nx - 1 else i + 1
            for p in range(n_momenta):
                centre = values[i, p]
                slope = _minmod(centre - values[left, p], values[right, p] - centre)
                correction = half_remaining[p] * slope
                # Each velocity uses the face downstream of its donor cell.
                if courant[p] >= 0:
                    flux[i, p] = courant[p] * (centre + correction)
                else:
                    flux[left, p] = courant[p] * (centre - correction)

        for i in range(nx):
            left = nx - 1 if i == 0 else i - 1
            for p in range(n_momenta):
                scratch[i, p] = values[i, p] - (flux[i, p] - flux[left, p])
        values, scratch = scratch, values

    return values, scratch
