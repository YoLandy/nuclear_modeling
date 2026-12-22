"""First-order upwind transport on a periodic line."""

import numpy as np
from numba import njit


@njit(cache=True)
def advance_upwind(values, scratch, courant, steps):
    """First-order upwind. Return the current and spare arrays after alternating buffers."""
    nx, n_momenta = values.shape
    from_left = np.maximum(courant, 0.0)
    from_right = np.maximum(-courant, 0.0)
    retained = 1.0 - np.abs(courant)

    for _ in range(steps):
        for i in range(nx):
            left = nx - 1 if i == 0 else i - 1
            right = 0 if i == nx - 1 else i + 1
            for p in range(n_momenta):
                scratch[i, p] = (
                    retained[p] * values[i, p]
                    + from_left[p] * values[left, p]
                    + from_right[p] * values[right, p]
                )
        values, scratch = scratch, values

    return values, scratch
