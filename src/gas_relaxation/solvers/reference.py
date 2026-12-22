"""Collisionless reference for the volume-mean concentration in the right chamber.

All flights use continuous velocities and exact planar intersections. With
unit bath, gas and wall temperatures the reversed diffuse boundary kernel
samples the equilibrium *flux* at each wall hit.
"""

from math import erf, expm1, pi, sqrt
from numbers import Integral

import numpy as np
from numba import njit, prange

LENGTH = 1.5
AREA = 0.5**2 - (5 / 16) ** 2 / 2
DIAGONAL = 11 / 16
INV_SQRT2 = 1 / sqrt(2)


def trapped_fraction(t):
    """Probability that a Maxwellian tracer in R has met neither x end in time t."""
    if not np.isfinite(t) or t < 0:
        raise ValueError("Expected finite nonnegative time.")
    if t == 0:
        return 1.0
    a = LENGTH / t
    return erf(a / sqrt(2)) + sqrt(2 / pi) * expm1(-0.5 * a * a) / a


def well_mixed(times, transmission):
    """Quasi-steady channel, instant mixing in R and Maxwellian incident fluxes."""
    if not 0 < transmission <= 1:
        raise ValueError("Transmission probability must be in (0,1].")
    times = np.asarray(times, dtype=float)
    if not np.isfinite(times).all() or np.any(times < 0):
        raise ValueError("Expected finite nonnegative times.")
    tau = LENGTH * sqrt(2 * pi) / (AREA * transmission)
    return -np.expm1(-times / tau)


@njit(cache=True)
def _normal_speed():
    # Normalized inward density c exp(-c*c/2) on the positive half-axis.
    return np.sqrt(-2.0 * np.log1p(-np.random.random()))


@njit(cache=True)
def _fold(position, velocity, dt):
    """Exact specular flight in [0,1] with arbitrarily many side reflections."""
    s = (position + velocity * dt) % 2.0
    if s > 1.0:
        return 2.0 - s, -velocity
    return s, velocity


@njit(cache=True)
def _open(y, z):
    return y <= 0.5 and z <= 0.5 and y + z <= DIAGONAL


@njit(cache=True)
def _next_face(x, y, z, vx, vy, vz):
    """Quarter channel. Codes 0/1 are exits, 2/3 mirrors, 4/5/6 diffuse."""
    duration = np.inf
    face = -1
    if vx != 0.0:
        face = 1 if vx > 0 else 0
        duration = (face - x) / vx
    if vy != 0.0:
        step = (0.5 - y) / vy if vy > 0 else -y / vy
        if step < duration:
            duration, face = step, 4 if vy > 0 else 2
    if vz != 0.0:
        step = (0.5 - z) / vz if vz > 0 else -z / vz
        if step < duration:
            duration, face = step, 5 if vz > 0 else 3
    if vy + vz > 0:
        step = (DIAGONAL - y - z) / (vy + vz)
        if step < duration:
            duration, face = step, 6
    return max(duration, 0.0), face


@njit(cache=True)
def _bounce(face, vx, vy, vz):
    if face == 2:
        return vx, -vy, vz
    if face == 3:
        return vx, vy, -vz
    normal = _normal_speed()
    axial, tangent = np.random.normal(), np.random.normal()
    if face == 4:
        return axial, -normal, tangent
    if face == 5:
        return axial, tangent, -normal
    # Inward normal (0,-1,-1)/sqrt(2), tangent (0,1,-1)/sqrt(2).
    return axial, (tangent - normal) * INV_SQRT2, (-tangent - normal) * INV_SQRT2


@njit(cache=True)
def _passage(x, y, z, vx, vy, vz, t, times, changes):
    """Fly up to an exit of the channel. Record *signed* midplane crossings."""
    while True:
        dt, face = _next_face(x, y, z, vx, vy, vz)
        end = x + vx * dt
        if len(times) and (x < 0.5) != (end < 0.5):
            when = t + (0.5 - x) / vx
            if when <= times[-1]:
                changes[np.searchsorted(times, when)] += 1 if vx < 0 else -1
        t += dt
        y += vy * dt
        z += vz * dt
        x = end
        if face <= 1 or (len(times) and t >= times[-1]):
            return face, y, z, vx, vy, vz, t
        vx, vy, vz = _bounce(face, vx, vy, vz)


@njit(cache=True)
def _trace_right(times, changes, untouched):
    # Time reversal of an equilibrium velocity has the same Maxwellian law.
    x = 1.0 + LENGTH * np.random.random()
    y, z = np.random.random(), np.random.random()
    vx, vy, vz = np.random.normal(), np.random.normal(), np.random.normal()
    t = 0.0
    while t < times[-1]:
        wall_x = 1.0 if vx < 0.0 else 1.0 + LENGTH
        dt = (wall_x - x) / vx if vx != 0.0 else np.inf
        if t == 0.0:
            untouched[np.searchsorted(times, dt)] += 1
        t += dt
        if t >= times[-1]:
            return
        y, vy = _fold(y, vy, dt)
        z, vz = _fold(z, vz, dt)
        x = wall_x
        if x == 1.0 and _open(y, z):
            face, y, z, vx, vy, vz, t = _passage(x, y, z, vx, vy, vz, t, times, changes)
            if face == 0:
                # Tracing further in the left chamber gives g=1, whether we
                # reach AH or the initial instant first. No recrossing is possible.
                return
        else:
            vx = _normal_speed() if x == 1.0 else -_normal_speed()
            vy, vz = np.random.normal(), np.random.normal()


@njit(cache=True, parallel=True)
def _sample(times, batches, size, seed):
    changes = np.zeros((batches, len(times)), dtype=np.int64)
    untouched = np.zeros((batches, len(times) + 1), dtype=np.int64)
    crosses = np.zeros(batches, dtype=np.int64)
    empty = np.empty(0)
    for j in prange(batches):
        np.random.seed(seed + j)
        # Independent unit-flux injection at the entrance for the simple model.
        count = 0
        for _ in range(size):
            y, z = np.random.random() * 0.5, np.random.random() * 0.5
            while not _open(y, z):
                y, z = np.random.random() * 0.5, np.random.random() * 0.5
            face, _, _, _, _, _, _ = _passage(
                0.0,
                y,
                z,
                _normal_speed(),
                np.random.normal(),
                np.random.normal(),
                0.0,
                empty,
                changes[j],
            )
            if face == 1:
                count += 1
        crosses[j] = count
        np.random.seed(seed + batches + j)
        for _ in range(size):
            _trace_right(times, changes[j], untouched[j])
    return changes, untouched, crosses


def reference(times, *, batches=128, size=100_000, seed=271828):
    """Sample the vacuum-start reference by tracing right-chamber paths backwards.

    Return two (batches, times) arrays of counts (paths reaching the filled
    region, paths still between the ends), and one transmission count per batch.
    """
    times = np.asarray(times, dtype=float)
    if (
        times.ndim != 1
        or not len(times)
        or not np.all(np.isfinite(times))
        or times[0] != 0
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Sampling times must start at zero and increase strictly.")
    if not all(isinstance(v, Integral) for v in (batches, size, seed)):
        raise ValueError("Batch count, size and seed must be integers.")
    if batches < 1 or size < 1 or not 0 <= seed <= 2**32 - 2 * batches:
        raise ValueError("Positive batch count/size and valid random seeds required.")
    changes, exits, transmitted = _sample(times, batches, size, seed)
    filled = changes.cumsum(axis=1)
    untouched = size - exits.cumsum(axis=1)[:, :-1]
    if filled.min() < 0 or np.any(filled + untouched > size) or np.any(filled[:, 0]):
        raise ArithmeticError("Inconsistent trajectory occupancy.")
    return filled, untouched, transmitted
