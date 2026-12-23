"""Uniform quarter-domain mesh of the octagonal channel, with oriented FV faces.

Lengths are in channel widths. The reservoirs span 0 <= y,z <= 1, the
channel spans 0 <= x <= 1 and the diagonal wall is at y + z = 11/16.
"""

from dataclasses import dataclass
from enum import IntEnum
from numbers import Integral

import numpy as np
from numpy.typing import NDArray


class FaceTag(IntEnum):
    """Face types used by the transport kernels and the mesh exporter."""

    INTERIOR = 0
    INLET = 1
    PITCH_SYMMETRY = 2
    CENTER_SYMMETRY = 3
    MEMBRANE = 4
    CHANNEL_WALL = 5
    END_WALL = 6


# The compiled kernels import plain integer constants, as before.
INTERIOR = FaceTag.INTERIOR.value
INLET = FaceTag.INLET.value
PITCH_SYMMETRY = FaceTag.PITCH_SYMMETRY.value
CENTER_SYMMETRY = FaceTag.CENTER_SYMMETRY.value


class Zone(IntEnum):
    """Cell regions with stable numeric IDs in saved fields and meshes."""

    UPSTREAM = 11
    CHANNEL = 12
    DOWNSTREAM = 13


@dataclass(frozen=True, slots=True)
class ChannelMesh:
    """One entry per face. Area vectors point out of the owner cell.

    Boundary faces have neighbor = -1. Internal faces have tag FaceTag.INTERIOR.
    The tags and zones arrays store the integer IDs of FaceTag and Zone.
    All connectivity arrays use zero-based indices.
    """

    resolution: int  # Cells across the channel width W, with spacing h = W / resolution.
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


def _boundary_tag(coords, n) -> FaceTag:
    """Identify a boundary by its coordinates in integer mesh units."""
    x, y, z = zip(*coords)
    if min(x) == max(x):
        if x[0] == -3 * n // 2:
            return FaceTag.INLET
        if x[0] == 5 * n // 2:
            return FaceTag.END_WALL
        return FaceTag.MEMBRANE
    if max(y) == 0 or max(z) == 0:
        return FaceTag.CENTER_SYMMETRY
    if min(y) == n or min(z) == n:
        return FaceTag.PITCH_SYMMETRY
    return FaceTag.CHANNEL_WALL


def build_channel_mesh(resolution: int = 16) -> ChannelMesh:
    """Extrude squares and triangles to mesh one quarter of the channel and reservoirs.

    `resolution` counts cells across the full channel width W. The uniform
    spacing is W / resolution, or 1 / resolution in units of W. A positive
    multiple of 16 places the diagonal wall y + z = 11 W / 16 on mesh edges.
    """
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
        zone = Zone.UPSTREAM if k < 0 else Zone.CHANNEL if k < n else Zone.DOWNSTREAM
        layer = channel if zone == Zone.CHANNEL else chamber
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
            zones.append(zone.value)
            cells.append(left + right)

    points = list(node_ids)
    tags = np.full(len(faces), FaceTag.INTERIOR, dtype=np.int64)
    for index in unmatched.values():
        tags[index] = _boundary_tag((points[i] for i in faces[index]), n)
    return ChannelMesh(
        resolution=n,
        centers=np.asarray(centers) / n,
        volumes=np.asarray(volumes) / n**3,
        zones=np.asarray(zones, dtype=np.int64),
        owner=np.asarray(owner),
        neighbor=np.asarray(neighbor),
        tags=tags,
        area_vectors=np.asarray(vectors) / n**2,
        points=np.asarray(points) / n,
        cells=tuple(cells),
        faces=tuple(faces),
    )
