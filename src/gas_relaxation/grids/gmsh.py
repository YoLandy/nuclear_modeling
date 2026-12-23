"""Export a channel mesh as ASCII Gmsh 2.2."""

from itertools import chain
from pathlib import Path

import numpy as np

from .channel import ChannelMesh, FaceTag, Zone

GROUPS = {
    FaceTag.INLET: (2, "AH_external"),
    FaceTag.PITCH_SYMMETRY: (2, "AB_EF_mid_pitch_symmetry"),
    FaceTag.CENTER_SYMMETRY: (2, "HG_center_symmetry"),
    FaceTag.MEMBRANE: (2, "BC_DE_membrane_faces"),
    FaceTag.CHANNEL_WALL: (2, "CD_channel_walls"),
    FaceTag.END_WALL: (2, "FG_end_wall"),
    Zone.UPSTREAM: (3, "upstream"),
    Zone.CHANNEL: (3, "channel"),
    Zone.DOWNSTREAM: (3, "downstream"),
}


def write_msh(mesh: ChannelMesh, path: str | Path) -> None:
    """Write gas cells and labeled boundary faces with one-based node indices."""
    boundary = np.flatnonzero(mesh.tags != FaceTag.INTERIOR)
    element_type = {3: 2, 4: 3, 6: 6, 8: 5}
    with Path(path).open("w", encoding="ascii") as out:
        out.write(f"$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n{len(GROUPS)}\n")
        out.writelines(f'{dim} {tag:d} "{name}"\n' for tag, (dim, name) in GROUPS.items())
        out.write(f"$EndPhysicalNames\n$Nodes\n{len(mesh.points)}\n")
        out.writelines(
            f"{i} {x:.15g} {y:.15g} {z:.15g}\n" for i, (x, y, z) in enumerate(mesh.points, 1)
        )
        out.write(f"$EndNodes\n$Elements\n{len(boundary) + len(mesh.cells)}\n")
        surfaces = ((mesh.faces[f], mesh.tags[f]) for f in boundary)
        for i, (nodes, tag) in enumerate(chain(zip(mesh.cells, mesh.zones), surfaces), 1):
            ids = " ".join(str(node + 1) for node in nodes)
            out.write(f"{i} {element_type[len(nodes)]} 2 {tag} {tag} {ids}\n")
        out.write("$EndElements\n")
