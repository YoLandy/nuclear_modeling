"""Evaluate the collision integral and apply conservative updates to both gases."""

import numpy as np
from numba import njit

from ..model import Distribution, Floats
from .projection import project
from .sampling import CollisionBatch, Indices


def prepare_cross(
    a: Distribution, b: Distribution, batch: CollisionBatch
) -> tuple[Indices, Indices, Indices, Indices, Floats, Floats, Floats]:
    """Project pairs once for cells with the same two momentum grids and masses."""
    projection_a = project(a.grid, batch.outgoing_a)
    projection_b = project(b.grid, batch.outgoing_b)
    valid = projection_a.valid & projection_b.valid
    ia, ib = batch.incoming_a[valid], batch.incoming_b[valid]
    nodes_a, nodes_b = projection_a.nodes[valid], projection_b.nodes[valid]
    weights_a, weights_b = projection_a.weights[valid], projection_b.weights[valid]

    velocities = a.grid.points[ia] / a.species.mass - b.grid.points[ib] / b.species.mass
    relative_speeds = np.linalg.norm(velocities, axis=1)
    return ia, ib, nodes_a, nodes_b, weights_a, weights_b, relative_speeds


def advance(a: Distribution, b: Distribution, batch: CollisionBatch, scale: float) -> int:
    pairs = prepare_cross(a, b, batch)
    ia, ib, nodes_a, nodes_b, weights_a, weights_b, _ = pairs
    rates = collision_rates(a.values, b.values, *pairs)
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
def collision_rates(fa, fb, ia, ib, nodes_a, nodes_b, weights_a, weights_b, speeds):
    """Use the incoming distribution and the weighted outgoing log distribution."""
    rates = np.zeros(len(ia), dtype=np.float64)
    floor = 1e-300
    threshold = 1e-15
    for i in range(len(ia)):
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
