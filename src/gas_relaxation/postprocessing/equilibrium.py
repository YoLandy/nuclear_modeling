"""Stopping criteria and diagnostics for filling an open channel."""

import itertools
from math import fsum

import numpy as np

from ..diagnostics import particle_number
from ..grids.channel import ChannelMesh, Zone

RIGHT_DENSITY = 1e-7
WINDOW = 10
TOLERANCE = 1e-3
MAX_CHANGE = 2e-4
ERRORS = ("density_error", "temperature_error", "max_speed")


def plateau(right):
    """Check the downstream mean on a full window of unit-spaced samples."""
    if len(right) <= WINDOW:
        return False
    recent = np.asarray(right[-WINDOW - 1 :])
    return np.max(np.abs(recent - 1.0)) <= TOLERANCE and np.ptp(recent) <= MAX_CHANGE


def converged(rows):
    """Require small errors in every cell, not just a nearly constant mean."""
    recent = rows[-WINDOW - 1 :]
    if any(b["t"] - a["t"] != 1 for a, b in itertools.pairwise(recent)):
        return False
    return plateau([r["n_right"] for r in recent]) and all(
        r[key] <= TOLERANCE for r in recent for key in ERRORS
    )


def measure(
    t,
    mesh: ChannelMesh,
    n,
    u,
    temp,
    net,
    right_density=RIGHT_DENSITY,
    *,
    equilibrium_temperature=1.0,
):
    """Track global conservation and a probe next to the downstream membrane."""
    corner = np.argmin(np.sum((mesh.centers - [1.0, 1.0, 1.0]) ** 2, axis=1))
    # The two reservoirs and the channel halves have equal volumes on each side.
    half_volume = fsum(mesh.volumes) / 2
    initial = half_volume + half_volume * right_density
    total = particle_number(mesh.volumes, n)
    residual = total - initial - net
    filled = n > 0
    if not (
        abs(residual) < 1e-9
        and n.min() >= 0
        and n.max() <= 1 + 1e-10
        and np.isfinite(u[filled]).all()
        and np.isfinite(temp[filled]).all()
        and np.all(temp[filled] >= -1e-12)
    ):
        raise ArithmeticError(f"Invalid fields or balance at t={t}, residual={residual}")

    def mean(zone):
        mask = mesh.zones == zone
        return np.average(n[mask], weights=mesh.volumes[mask])

    return {
        "t": t,
        "particles": total,
        "net_in_AH": net,
        "residual": residual,
        "n_left": mean(Zone.UPSTREAM),
        "n_channel": mean(Zone.CHANNEL),
        "n_right": mean(Zone.DOWNSTREAM),
        "density_error": np.max(np.abs(n - 1)),
        "temperature_error": np.max(np.abs(temp - equilibrium_temperature)),
        "max_speed": np.linalg.norm(u, axis=1).max(),
        "n_corner": n[corner],
        "ux_corner": u[corner, 0],
        "pressure_corner": n[corner] * temp[corner],
        "converged": 0,
    }
