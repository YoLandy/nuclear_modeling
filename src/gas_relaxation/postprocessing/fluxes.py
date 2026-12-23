"""Signed particle currents in the two axial velocity half-spaces."""

import numpy as np

from ..grids.channel import FaceTag
from ..solvers.channel import FreeMolecularTransport


def currents(g, solver: FreeMolecularTransport):
    """Signed vector currents per unit area in each half of velocity space."""
    weighted = solver.weights[:, None] * solver.grid.points
    positive = solver.grid.points[:, 0, None] > 0
    coeff = np.column_stack((weighted * positive, weighted * ~positive))
    j = g @ coeff
    return j[:, :3], j[:, 3:]


def fg_flux(solver: FreeMolecularTransport, g_fg):
    """Reconstruct the trace prescribed by the diffuse wall, not the last cell."""
    kinds = np.unique(solver.faces.kind[solver.faces.tag == FaceTag.END_WALL])
    if len(kinds) != 1:
        raise ValueError("Expected a single orientation for the FG wall.")
    nw = g_fg @ solver.rates.wall_weights[kinds[0]]
    vx = solver.grid.points[:, 0]
    toward = g_fg @ (solver.weights * np.maximum(vx, 0.0))
    away = nw * (solver.weights @ np.maximum(-vx, 0.0))
    return toward, away
