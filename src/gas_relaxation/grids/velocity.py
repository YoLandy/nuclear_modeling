"""Tensor-product quadrature for a three-dimensional unit Maxwellian."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..model import Floats


@dataclass(frozen=True)
class VelocityRule:
    """Discrete velocities, Maxwellian weights and reflection indices by axis."""

    points: Floats
    weights: Floats
    mirror: NDArray[np.int64]


def maxwell_rule(order: int) -> VelocityRule:
    """Tensor product of Gaussian rules on each half of N(0, 1).

    Stieltjes recurrence for the half-normal measure, integrated on [0, 12]
    with a high-order auxiliary Legendre rule. Splitting at zero resolves
    half-space moments at axis-aligned faces without a zero velocity node.
    """
    if not isinstance(order, int) or not 2 <= order <= 16:
        raise ValueError("Use 2 to 16 positive nodes per velocity axis.")
    x, w = np.polynomial.legendre.leggauss(128)
    x = 6.0 * (1.0 + x)
    w *= np.exp(-0.5 * x**2)
    p = np.sqrt(w / w.sum())
    previous = np.zeros_like(p)
    beta = 0.0
    jacobi = np.zeros((order, order))
    for i in range(order):
        alpha = p @ (x * p)
        jacobi[i, i] = alpha
        if i:
            jacobi[i - 1, i] = jacobi[i, i - 1] = beta
        remainder = (x - alpha) * p - beta * previous
        beta = np.linalg.norm(remainder)
        p, previous = remainder / beta, p
    v, basis = np.linalg.eigh(jacobi)
    half_weights = 0.5 * basis[0] ** 2
    v = np.r_[-v[::-1], v]
    w = np.r_[half_weights[::-1], half_weights]
    points = np.stack(np.meshgrid(v, v, v, indexing="ij"), axis=-1).reshape(-1, 3)
    weights = (w[:, None, None] * w[None, :, None] * w[None, None, :]).ravel()
    indices = np.arange(len(points)).reshape((2 * order,) * 3)
    mirror = np.stack([np.flip(indices, axis=i).ravel() for i in range(3)])
    return VelocityRule(points, weights, mirror)
