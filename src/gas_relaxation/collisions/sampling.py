"""Sample candidate pairs and compute outgoing momenta for elastic collisions."""

from dataclasses import dataclass
from math import cos, hypot, sin

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

from ..model import Distribution, Floats

Indices = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class CollisionBatch:
    incoming_a: Indices
    incoming_b: Indices
    outgoing_a: Floats
    outgoing_b: Floats

    def validate(self, size_a: int, size_b: int) -> None:
        """Check row alignment and grid indices before entering unchecked kernels."""
        n = self.incoming_a.size
        if (
            self.incoming_a.shape != (n,)
            or self.incoming_b.shape != (n,)
            or self.outgoing_a.shape != (n, 3)
            or self.outgoing_b.shape != (n, 3)
        ):
            raise ValueError(
                "CollisionBatch expects (n,) indices and (n, 3) momenta for both gases."
            )
        for indices, size in ((self.incoming_a, size_a), (self.incoming_b, size_b)):
            if indices.dtype.kind not in "iu":
                raise ValueError("CollisionBatch indices must be integers.")
            if n and (indices.min() < 0 or indices.max() >= size):
                raise ValueError("CollisionBatch index outside its momentum grid.")


def sampleable_nodes(state: Distribution) -> Indices:
    points = state.grid.points
    return np.flatnonzero(np.einsum("ij,ij->i", points, points) < state.grid.spec.cutoff**2)


def sample_collisions(
    a: Distribution,
    b: Distribution,
    allowed_a: Indices,
    allowed_b: Indices,
    samples: int,
    rng: np.random.Generator,
) -> CollisionBatch:
    ia = rng.choice(allowed_a, size=samples)
    ib = rng.choice(allowed_b, size=samples)

    # Keep the original einsum order at the strict cutoff, and consume RNG
    # draws in the same order. Gather full momentum rows only for survivors.
    difference = _differences(a.grid.points, b.grid.points, ia, ib)
    keep = np.flatnonzero(np.einsum("ij,ij->i", difference, difference) < a.grid.spec.cutoff**2)
    ia, ib = ia[keep], ib[keep]
    pa, pb = a.grid.points.take(ia, axis=0), b.grid.points.take(ib, axis=0)
    theta = np.arccos(rng.random(len(ia)))
    azimuth = rng.uniform(0, 2 * np.pi, size=len(ia))
    outgoing_a, outgoing_b = elastic_momenta(pa, pb, a.species.mass, b.species.mass, theta, azimuth)
    keep = (np.einsum("ij,ij->i", outgoing_a, outgoing_a) < a.grid.spec.cutoff**2) & (
        np.einsum("ij,ij->i", outgoing_b, outgoing_b) < b.grid.spec.cutoff**2
    )
    rows = np.flatnonzero(keep)
    return CollisionBatch(
        ia[rows], ib[rows], outgoing_a.take(rows, axis=0), outgoing_b.take(rows, axis=0)
    )


@njit(cache=True, boundscheck=True)
def _differences(points_a, points_b, ia, ib):
    result = np.empty((len(ia), 3))
    for i in range(len(ia)):
        for j in range(3):
            result[i, j] = points_b[ib[i], j] - points_a[ia[i], j]
    return result


@njit(cache=True)
def rotate_relative_velocity(gx, gy, gz, theta, azimuth):
    transverse = hypot(gx, gy)
    speed = hypot(transverse, gz)
    ct, st = cos(theta), sin(theta)
    ca, sa = cos(azimuth), sin(azimuth)

    if transverse == 0:
        return speed * sa * st, speed * ca * st, gz * ct

    ux, uy = gx / transverse, gy / transverse
    return (
        gx * ct - ux * gz * ca * st + speed * uy * sa * st,
        gy * ct - uy * gz * ca * st - speed * ux * sa * st,
        gz * ct + transverse * ca * st,
    )


@njit(cache=True, parallel=True)
def elastic_momenta(pa, pb, mass_a, mass_b, theta, azimuth):
    """Rotate relative velocity and keep the centre-of-mass velocity fixed."""
    outgoing_a, outgoing_b = np.empty_like(pa), np.empty_like(pb)
    reduced_mass = mass_a * mass_b / (mass_a + mass_b)
    fraction_a = mass_a / (mass_a + mass_b)
    for i in prange(len(pa)):
        ax, ay, az = pa[i]
        bx, by, bz = pb[i]
        vx = bx / mass_b - ax / mass_a
        vy = by / mass_b - ay / mass_a
        vz = bz / mass_b - az / mass_a
        gx, gy, gz = rotate_relative_velocity(vx, vy, vz, theta[i], azimuth[i])
        total_x, total_y, total_z = ax + bx, ay + by, az + bz
        outgoing_a[i, 0] = fraction_a * total_x - reduced_mass * gx
        outgoing_a[i, 1] = fraction_a * total_y - reduced_mass * gy
        outgoing_a[i, 2] = fraction_a * total_z - reduced_mass * gz
        outgoing_b[i, 0] = total_x - outgoing_a[i, 0]
        outgoing_b[i, 1] = total_y - outgoing_a[i, 1]
        outgoing_b[i, 2] = total_z - outgoing_a[i, 2]
    return outgoing_a, outgoing_b
