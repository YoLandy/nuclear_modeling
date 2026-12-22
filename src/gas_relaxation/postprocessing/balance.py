"""One-step number balance from the six upwind traces at each downstream corner."""

from dataclasses import dataclass

import numpy as np

from ..grids.channel import END_WALL, INTERIOR, MEMBRANE, PITCH_SYMMETRY, build_channel_mesh
from ..grids.velocity import maxwell_rule
from ..solvers.channel import FreeMolecularTransport, SymmetricChannel

NAMES = ("DE", "FG")
FACES = ("-x", "+x", "-y", "+y", "-z", "+z")


@dataclass(frozen=True, slots=True)
class Face:
    """Incoming and outgoing quadrature weights for one oriented cell face."""

    tag: int
    area: float
    donor: int
    permutation: np.ndarray | None
    wall: np.ndarray | None
    incoming: np.ndarray
    outgoing: np.ndarray

    def currents(self, g, own):
        """Positive one-way number currents per area, relative to the cell."""
        if self.wall is not None:
            # The solver applies this constant incoming g on a diffuse wall.
            inflow = (self.wall @ own) * self.incoming.sum()
        else:
            source = g[self.donor]
            if self.permutation is not None:
                source = source[self.permutation]
            inflow = self.incoming @ source
        return inflow, self.outgoing @ own


def corner_stencil(solver, state, cell):
    """Orient mesh area vectors independently of the step kernel."""
    mesh, rule = solver.mesh, solver.rule
    if state.swap[cell]:
        raise ValueError("Expected a corner in the stored symmetry sector.")
    faces = {}
    for f in np.flatnonzero((mesh.owner == cell) | (mesh.neighbor == cell)):
        owner = mesh.owner[f] == cell
        area_vector = mesh.area_vectors[f] * (1 if owner else -1)
        area = np.linalg.norm(area_vector)
        axis = np.argmax(abs(area_vector))
        if np.count_nonzero(area_vector) != 1:
            raise ValueError("Expected an axis-aligned corner cell.")
        s = rule.points @ (area_vector / area)
        tag = mesh.tags[f]
        donor, perm, wall = cell, None, None
        if tag == INTERIOR:
            donor = mesh.neighbor[f] if owner else mesh.owner[f]
            if state.swap[donor]:
                perm = state.perm
        elif tag == PITCH_SYMMETRY:
            perm = rule.mirror[axis]
        elif tag in (MEMBRANE, END_WALL):
            # Use the same incoming boundary value as the numerical update.
            section = slice(solver.offsets[cell], solver.offsets[cell + 1])
            kind = solver.kind[section][solver.tag[section] == tag].item()
            wall = solver.wall_weights[kind]
        else:
            raise ValueError(f"Unexpected boundary {tag} at a downstream corner")
        index = 2 * axis + int(area_vector[axis] > 0)
        faces[index] = Face(
            tag,
            area,
            state.mapping[donor],
            perm,
            wall,
            rule.weights * np.maximum(-s, 0.0),
            rule.weights * np.maximum(s, 0.0),
        )
    return [faces[k] for k in range(6)]


def setup(order=8, *, resolution=16, right_density=1e-7):
    """Locate the DE and FG corners on the diagonal of the right reservoir."""
    mesh = build_channel_mesh(resolution)
    solver = FreeMolecularTransport(mesh, maxwell_rule(order))
    state = SymmetricChannel(solver, solver.time_step(), right_density=right_density)
    cells = np.array(
        [np.argmin(np.linalg.norm(mesh.centers - [x, 1, 1], axis=1)) for x in (1.0, 2.5)]
    )
    faces = [corner_stencil(solver, state, i) for i in cells]
    return solver, state, cells, faces


def sample(solver, state, cells, faces):
    """Measure at the old time, then advance the actual solver by one step."""
    rows = state.mapping[cells]
    g = state.g[rows]
    currents = np.array(
        [[face.currents(state.g, own) for face in stencil] for own, stencil in zip(g, faces)]
    )
    weights = solver.rule.weights
    before = g @ weights
    state.advance(1)
    after = state.g[rows] @ weights
    return before, after, currents
