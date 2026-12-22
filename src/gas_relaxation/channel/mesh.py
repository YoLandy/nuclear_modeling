"""Uniform quarter-domain mesh of the octagonal channel, with oriented FV faces.

Lengths are in channel widths. The reservoirs span 0 <= y,z <= 1, the
channel spans 0 <= x <= 1 and the diagonal wall is at y + z = 11/16.
"""

from dataclasses import dataclass
from itertools import chain
from numbers import Integral
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

# Stable integer IDs used in the Gmsh export and in the Numba kernels.
INTERIOR = 0
INLET = 1
PITCH_SYMMETRY = 2
CENTER_SYMMETRY = 3
MEMBRANE = 4
CHANNEL_WALL = 5
END_WALL = 6
UPSTREAM = 11
CHANNEL = 12
DOWNSTREAM = 13

GROUPS = {
    INLET: (2, "AH_external"),
    PITCH_SYMMETRY: (2, "AB_EF_mid_pitch_symmetry"),
    CENTER_SYMMETRY: (2, "HG_center_symmetry"),
    MEMBRANE: (2, "BC_DE_membrane_faces"),
    CHANNEL_WALL: (2, "CD_channel_walls"),
    END_WALL: (2, "FG_end_wall"),
    UPSTREAM: (3, "upstream"),
    CHANNEL: (3, "channel"),
    DOWNSTREAM: (3, "downstream"),
}


@dataclass(frozen=True, slots=True)
class ChannelMesh:
    """One entry per face. Area vectors point out of the owner cell.

    Boundary faces have neighbor = -1. Internal faces have tag = 0.
    All connectivity arrays use zero-based indices.
    """

    resolution: int
    centers: NDArray[np.float64]
    volumes: NDArray[np.float64]
    zones: NDArray[np.int64]
    owner: NDArray[np.int64]
    neighbor: NDArray[np.int64]
    tags: NDArray[np.int64]
    area_vectors: NDArray[np.float64]
    points: NDArray[np.float64]
    cells: tuple[tuple[int, ...], ...]
    faces: tuple[tuple[int, ...], ...]

    def write_msh(self, path: str | Path) -> None:
        """Write gas cells and labeled boundary faces in ASCII Gmsh 2.2."""
        boundary = np.flatnonzero(self.tags)
        element_type = {3: 2, 4: 3, 6: 6, 8: 5}
        with Path(path).open("w", encoding="ascii") as out:
            out.write(f"$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n{len(GROUPS)}\n")
            out.writelines(f'{dim} {tag} "{name}"\n' for tag, (dim, name) in GROUPS.items())
            out.write(f"$EndPhysicalNames\n$Nodes\n{len(self.points)}\n")
            out.writelines(
                f"{i} {x:.15g} {y:.15g} {z:.15g}\n" for i, (x, y, z) in enumerate(self.points, 1)
            )
            out.write(f"$EndNodes\n$Elements\n{len(boundary) + len(self.cells)}\n")
            surfaces = ((self.faces[f], self.tags[f]) for f in boundary)
            for i, (nodes, tag) in enumerate(chain(zip(self.cells, self.zones), surfaces), 1):
                ids = " ".join(str(node + 1) for node in nodes)
                out.write(f"{i} {element_type[len(nodes)]} 2 {tag} {tag} {ids}\n")
            out.write("$EndElements\n")


def _section(n):
    """CCW polygons in integer coordinates, flagged for passage through the channel."""
    cutoff = 11 * n // 16
    for i in range(n):
        for j in range(n):
            a, b, c, d = (i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)
            in_square = max(i, j) < n // 2
            if in_square and i + j + 1 == cutoff:
                # Split these squares in both reservoirs too so the interfaces match.
                yield (a, b, d), True
                yield (b, c, d), False
            else:
                yield (a, b, c, d), in_square and i + j + 2 <= cutoff


def _boundary_tag(coords, n):
    """Identify a boundary by its coordinates in integer mesh units."""
    x, y, z = zip(*coords)
    if min(x) == max(x):
        if x[0] == -3 * n // 2:
            return INLET
        if x[0] == 5 * n // 2:
            return END_WALL
        return MEMBRANE
    if max(y) == 0 or max(z) == 0:
        return CENTER_SYMMETRY
    if min(y) == n or min(z) == n:
        return PITCH_SYMMETRY
    return CHANNEL_WALL


def build_channel_mesh(resolution: int = 16) -> ChannelMesh:
    """Extrude a conforming grid of squares and triangles with spacing 1/resolution."""
    if not isinstance(resolution, Integral) or resolution <= 0 or resolution % 16:
        raise ValueError("resolution must be a positive multiple of 16 to align the octagon.")
    n = int(resolution)
    section = list(_section(n))
    chamber = [polygon for polygon, _ in section]
    channel = [polygon for polygon, inside in section if inside]
    node_ids, unmatched = {}, {}
    cells, centers, volumes, zones = [], [], [], []
    faces, owner, neighbor, vectors = [], [], [], []

    def plane(k, polygon):
        return tuple(node_ids.setdefault((k, *p), len(node_ids)) for p in polygon)

    def face(cell, nodes, vector):
        # Both owners encounter an internal face, in opposite orientations.
        # Keep the orientation from the first visit and pair it on the second.
        key = tuple(sorted(nodes))
        other = unmatched.pop(key, None)
        if other is None:
            unmatched[key] = len(faces)
            faces.append(nodes)
            vectors.append(vector)
            owner.append(cell)
            neighbor.append(-1)
        else:
            neighbor[other] = cell

    for k in range(-3 * n // 2, 5 * n // 2):
        zone = UPSTREAM if k < 0 else CHANNEL if k < n else DOWNSTREAM
        layer = channel if zone == CHANNEL else chamber
        for polygon in layer:
            cell = len(cells)
            left, right = plane(k, polygon), plane(k + 1, polygon)
            area = 0.5 if len(polygon) == 3 else 1.0
            face(cell, left[::-1], (-area, 0, 0))
            face(cell, right, (area, 0, 0))
            for i, (y, z) in enumerate(polygon):
                j = (i + 1) % len(polygon)
                y_next, z_next = polygon[j]
                face(cell, (left[i], left[j], right[j], right[i]), (0, z_next - z, y - y_next))
            y_nodes, z_nodes = zip(*polygon)
            centers.append((k + 0.5, sum(y_nodes) / len(polygon), sum(z_nodes) / len(polygon)))
            volumes.append(area)
            zones.append(zone)
            cells.append(left + right)

    points = list(node_ids)
    tags = np.zeros(len(faces), dtype=np.int64)
    for index in unmatched.values():
        tags[index] = _boundary_tag((points[i] for i in faces[index]), n)
    return ChannelMesh(
        resolution=n,
        centers=np.asarray(centers) / n,
        volumes=np.asarray(volumes) / n**3,
        zones=np.asarray(zones),
        owner=np.asarray(owner),
        neighbor=np.asarray(neighbor),
        tags=tags,
        area_vectors=np.asarray(vectors) / n**2,
        points=np.asarray(points) / n,
        cells=tuple(cells),
        faces=tuple(faces),
    )
