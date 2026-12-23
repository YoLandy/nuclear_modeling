"""Prepare geometry and upwind coefficients once, outside the channel time loop."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ..grids.channel import ChannelMesh, FaceTag
from ..grids.momentum import Floats

Indices = NDArray[np.int64]


@dataclass(frozen=True, slots=True)
class CellFaces:
    """Faces grouped by cell, with an outward orientation for each owner."""

    offsets: Indices  # Cell i uses entries offsets[i]:offsets[i + 1].
    donor: Indices
    tag: Indices
    kind: Indices  # Row of the inflow table for each oriented face.
    shape_id: Indices  # Row of the retention table for each cell.
    axis: Indices  # Normal axis for each kind of specular face.
    vectors: Floats  # Unique oriented face vectors S*n/V.
    counts: NDArray[np.int16]  # Number of faces of each kind in each cell shape.


@dataclass(frozen=True, slots=True)
class TransportRates:
    """Geometry and velocity factors independent of the time step."""

    in_rate: Floats
    loss_rate: Floats
    out_weight: Floats
    wall_weights: Floats


def index_cell_faces(mesh: ChannelMesh) -> CellFaces:
    """Group identical S*n/V vectors and count their occurrences in each cell shape."""
    # Every interior face occurs twice, with opposite orientations.
    interior = mesh.neighbor >= 0
    cell = np.r_[mesh.owner, mesh.neighbor[interior]]
    order = cell.argsort(kind="stable")
    cell = cell[order]
    tag = np.r_[mesh.tags, mesh.tags[interior]][order]
    areas = np.vstack((mesh.area_vectors, -mesh.area_vectors[interior]))[order]
    oriented = areas / mesh.volumes[cell, None]
    symmetry = np.isin(tag, (FaceTag.PITCH_SYMMETRY, FaceTag.CENTER_SYMMETRY))
    if np.any(np.count_nonzero(oriented[symmetry], axis=1) != 1):
        raise ValueError("Symmetry planes must be axis aligned.")

    # NumPy 2.0.0 returns (N, 1) inverse indices for axis=0. Keep indexing pairwise.
    vectors, kind = np.unique(oriented, axis=0, return_inverse=True)
    kind = kind.reshape(-1)
    counts = np.zeros((len(mesh.volumes), len(vectors)), dtype=np.int16)
    np.add.at(counts, (cell, kind), 1)
    shapes, shape = np.unique(counts, axis=0, return_inverse=True)
    return CellFaces(
        offsets=np.r_[0, np.cumsum(np.bincount(cell))],
        donor=np.r_[mesh.neighbor, mesh.owner[interior]][order],
        tag=tag,
        kind=kind,
        shape_id=shape.reshape(-1),
        axis=np.argmax(np.abs(vectors), axis=1),
        vectors=vectors,
        counts=shapes,
    )


def transport_rates(faces: CellFaces, velocities: Floats, weights: Floats) -> TransportRates:
    """Tabulate inflow per face, loss per cell and normalized diffuse reflection."""
    normal_speed = faces.vectors @ velocities.T
    in_rate = np.maximum(-normal_speed, 0.0)
    out_rate = np.maximum(normal_speed, 0.0)
    loss_rate = faces.counts @ out_rate
    if not np.allclose(loss_rate, faces.counts @ in_rate, rtol=1e-7, atol=1e-12):
        raise ValueError("Unbalanced face rates for a cell shape.")
    out_weight = out_rate * weights
    return TransportRates(
        in_rate=in_rate,
        loss_rate=loss_rate,
        out_weight=out_weight,
        wall_weights=out_weight / (in_rate @ weights)[:, None],
    )
