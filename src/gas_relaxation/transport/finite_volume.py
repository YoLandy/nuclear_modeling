"""Upwind finite-volume updates for full and symmetry-reduced channel storage."""

from numba import njit, prange

from ..grids.channel import CENTER_SYMMETRY, INLET, INTERIOR, PITCH_SYMMETRY
from .boundaries import add_diffuse_wall, add_inlet, add_reflected, reduced_inlet


@njit(cache=True, parallel=True)
def advance_full(
    g,
    target,
    offsets,
    donor,
    tag,
    kind,
    inflow,
    wall_weights,
    axis,
    mirror,
    retain,
    shape,
    volumes,
    flux_in,
    flux_out,
):
    """Gather old-time upwind traces. Only AH can change the particle number."""
    added = 0.0
    nv = g.shape[1]
    for i in prange(g.shape[0]):
        for k in range(nv):
            target[i, k] = retain[shape[i], k] * g[i, k]
        for face in range(offsets[i], offsets[i + 1]):
            r = kind[face]
            bc = tag[face]
            if bc == INTERIOR:
                j = donor[face]
                for k in range(nv):
                    target[i, k] += inflow[r, k] * g[j, k]
            elif bc == INLET:
                added += volumes[i] * add_inlet(target[i], g[i], inflow[r], flux_out[r], flux_in[r])
            elif bc == PITCH_SYMMETRY or bc == CENTER_SYMMETRY:
                add_reflected(target[i], g[i], inflow[r], mirror[axis[r]], nv)
            else:
                add_diffuse_wall(target[i], g[i], inflow[r], wall_weights[r], nv)
    return added


@njit(cache=True, parallel=True)
def advance_symmetric(
    g,
    target,
    first,
    offsets,
    donor,
    tag,
    kind,
    rates,
    wall,
    permutations,
    retain,
    shape,
    inlet,
    weights,
    volumes,
    order,
):
    """Leave the known incoming half of the upstream distribution untouched."""
    net = 0.0
    for cell in prange(len(order)):
        i = order[cell]
        stop = g.shape[1] if not first[i] else g.shape[1] // 2
        for k in range(stop):
            target[i, k] = retain[shape[i], k] * g[i, k]
        for f in range(offsets[i], offsets[i + 1]):
            j = donor[f]
            b = tag[f]
            r = kind[f]
            if b == INLET:
                net += volumes[i] * reduced_inlet(g[i], weights[r], stop)
                continue
            if first[i] and r == inlet:  # -x face contributes only to v_x > 0
                continue
            if b == INTERIOR:
                for k in range(stop):
                    target[i, k] += rates[r, k] * g[j, k]
            elif b < 0:
                add_reflected(target[i], g[j], rates[r], permutations[-b - 1], stop)
            else:
                add_diffuse_wall(target[i], g[i], rates[r], wall[r], stop)
    return net
