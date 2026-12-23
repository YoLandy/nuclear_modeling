"""Evaluate the collision integral and apply conservative updates to both gases."""

import numpy as np
from numba import njit, prange

from ..model import Distribution
from .projection import project
from .sampling import CollisionBatch


def advance(a: Distribution, b: Distribution, batch: CollisionBatch, scale: float) -> int:
    batch.validate(len(a.grid.points), len(b.grid.points))
    projection_a = project(a.grid, batch.outgoing_a)
    projection_b = project(b.grid, batch.outgoing_b)
    valid = projection_a.valid & projection_b.valid
    # Invalid pairs receive zero rates, skipped by apply_transfers. Avoid
    # copying four large stencil arrays before every update.
    ia, ib = batch.incoming_a, batch.incoming_b
    nodes_a, nodes_b = projection_a.nodes, projection_b.nodes
    weights_a, weights_b = projection_a.weights, projection_b.weights
    relative_speeds = _speeds(
        a.grid.points, b.grid.points, ia, ib, a.species.mass, b.species.mass, valid
    )
    rates = collision_rates(
        a.values,
        b.values,
        ia,
        ib,
        nodes_a,
        nodes_b,
        weights_a,
        weights_b,
        relative_speeds,
    )
    transfers = rates * scale
    if not np.isfinite(transfers).all():
        raise FloatingPointError("Collision integral produced a non-finite transfer.")

    return apply_transfers(
        a.values,
        b.values,
        ia,
        ib,
        nodes_a,
        nodes_b,
        weights_a,
        weights_b,
        transfers / a.grid.cell_volume,
        transfers / b.grid.cell_volume,
    )


@njit(cache=True)
def _speeds(pa, pb, ia, ib, ma, mb, valid):
    speeds = np.zeros(len(ia))
    for i in range(len(ia)):
        if valid[i]:
            a, b = ia[i], ib[i]
            dx = pa[a, 0] / ma - pb[b, 0] / mb
            dy = pa[a, 1] / ma - pb[b, 1] / mb
            dz = pa[a, 2] / ma - pb[b, 2] / mb
            speeds[i] = np.sqrt(dx * dx + dy * dy + dz * dz)
    return speeds


@njit(cache=True, parallel=True)
def collision_rates(fa, fb, ia, ib, nodes_a, nodes_b, weights_a, weights_b, speeds):
    """Use the incoming distribution and the weighted outgoing log distribution."""
    rates = np.zeros(len(ia), dtype=np.float64)
    floor = 1e-300
    threshold = 1e-15
    for i in prange(len(ia)):
        if speeds[i] == 0:
            continue
        in_a, in_b = fa[ia[i]], fb[ib[i]]
        if in_a <= threshold or in_b <= threshold:
            continue

        log_out_a, log_out_b = 0.0, 0.0
        peak_a, peak_b = 0.0, 0.0
        for j in range(5):
            value_a = fa[nodes_a[i, j]]
            value_b = fb[nodes_b[i, j]]
            peak_a, peak_b = max(peak_a, value_a), max(peak_b, value_b)
            log_out_a += weights_a[i, j] * np.log(max(floor, value_a))
            log_out_b += weights_b[i, j] * np.log(max(floor, value_b))
        if peak_a > threshold and peak_b > threshold:
            rates[i] = (in_a * in_b - np.exp(log_out_a + log_out_b)) * speeds[i]
    return rates


@njit(cache=True)
def _can_apply(values, incoming, nodes, weights, amount):
    incoming_in_stencil = False
    for j in range(5):
        same_node = nodes[j] == incoming
        incoming_in_stencil |= same_node
        change = (weights[j] - same_node) * amount
        if values[nodes[j]] + change < 0:
            return False
    return incoming_in_stencil or values[incoming] - amount >= 0


@njit(cache=True)
def _apply(values, incoming, nodes, weights, amount):
    incoming_in_stencil = False
    for j in range(5):
        same_node = nodes[j] == incoming
        incoming_in_stencil |= same_node
        values[nodes[j]] += (weights[j] - same_node) * amount
    if not incoming_in_stencil:
        values[incoming] -= amount


@njit(cache=True)
def apply_transfers(fa, fb, ia, ib, nodes_a, nodes_b, weights_a, weights_b, amounts_a, amounts_b):
    """Apply each pair atomically, accounting for overlap with its incoming node."""
    applied = 0
    # Pairs can share nodes, so updates must be applied in sequence.
    for i in range(len(ia)):
        amount_a, amount_b = amounts_a[i], amounts_b[i]
        if amount_a == 0 and amount_b == 0:
            continue
        if _can_apply(fa, ia[i], nodes_a[i], weights_a[i], amount_a) and _can_apply(
            fb, ib[i], nodes_b[i], weights_b[i], amount_b
        ):
            _apply(fa, ia[i], nodes_a[i], weights_a[i], amount_a)
            _apply(fb, ib[i], nodes_b[i], weights_b[i], amount_b)
            applied += 1
    return applied
