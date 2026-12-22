"""Sample candidate pairs and compute outgoing momenta for elastic collisions."""

from dataclasses import dataclass
from math import cos, hypot, sin

import numpy as np
from numba import njit
from numpy.typing import NDArray

from ..model import Distribution, Floats

Indices = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class CollisionBatch:
    incoming_a: Indices
    incoming_b: Indices
    outgoing_a: Floats
    outgoing_b: Floats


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
    *,
    probabilities_a: Floats | None = None,
    probabilities_b: Floats | None = None,
) -> CollisionBatch:
    """Draw pairs from the allowed nodes, uniformly by default.

    Weighted sampling requires dividing the collision rate by the joint
    proposal probability when accumulating the integral.
    """
    ia = rng.choice(allowed_a, size=samples, p=probabilities_a)
    ib = rng.choice(allowed_b, size=samples, p=probabilities_b)
    pa, pb = a.grid.points[ia], b.grid.points[ib]

    # Preserve the reference notebook's cutoff on the difference of momenta.
    difference = pb - pa
    keep = np.einsum("ij,ij->i", difference, difference) < a.grid.spec.cutoff**2
    ia, ib, pa, pb = ia[keep], ib[keep], pa[keep], pb[keep]
    theta = np.arccos(rng.random(len(ia)))
    azimuth = rng.uniform(0, 2 * np.pi, size=len(ia))
    outgoing_a, outgoing_b = elastic_momenta(pa, pb, a.species.mass, b.species.mass, theta, azimuth)
    keep = (np.einsum("ij,ij->i", outgoing_a, outgoing_a) < a.grid.spec.cutoff**2) & (
        np.einsum("ij,ij->i", outgoing_b, outgoing_b) < b.grid.spec.cutoff**2
    )
    return CollisionBatch(ia[keep], ib[keep], outgoing_a[keep], outgoing_b[keep])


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


@njit(cache=True)
def elastic_momenta(pa, pb, mass_a, mass_b, theta, azimuth):
    """Rotate relative velocity and keep the centre-of-mass velocity fixed."""
    outgoing_a, outgoing_b = np.empty_like(pa), np.empty_like(pb)
    reduced_mass = mass_a * mass_b / (mass_a + mass_b)
    fraction_a = mass_a / (mass_a + mass_b)
    for i in range(len(pa)):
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
