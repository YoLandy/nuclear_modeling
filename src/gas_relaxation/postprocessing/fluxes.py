"""Signed particle currents in the two axial velocity half-spaces."""

import numpy as np

from ..grids.channel import END_WALL
from ..grids.velocity import VelocityRule
from ..solvers.channel import FreeMolecularTransport


def currents(g, rule: VelocityRule):
    """Signed vector currents per unit area in each half of velocity space."""
    weighted = rule.weights[:, None] * rule.points
    positive = rule.points[:, 0, None] > 0
    coeff = np.column_stack((weighted * positive, weighted * ~positive))
    j = g @ coeff
    return j[:, :3], j[:, 3:]


def fg_flux(solver: FreeMolecularTransport, g_fg):
    """Reconstruct the trace prescribed by the diffuse wall, not the last cell."""
    rule = solver.rule
    kinds = np.unique(solver.kind[solver.tag == END_WALL])
    if len(kinds) != 1:
        raise ValueError("Expected a single orientation for the FG wall.")
    nw = g_fg @ solver.wall_weights[kinds[0]]
    vx = rule.points[:, 0]
    toward = g_fg @ (rule.weights * np.maximum(vx, 0.0))
    away = nw * (rule.weights @ np.maximum(-vx, 0.0))
    return toward, away
