import numpy as np
import pytest

from gas_relaxation.grids.channel import FaceTag, Zone, build_channel_mesh
from gas_relaxation.grids.gmsh import write_msh


@pytest.fixture(scope="module")
def mesh():
    return build_channel_mesh()


def test_mesh_keeps_integer_face_and_zone_ids(mesh):
    assert mesh.tags.dtype == mesh.zones.dtype == np.int64
    np.testing.assert_array_equal(np.unique(mesh.tags), [0, 1, 2, 3, 4, 5, 6])
    np.testing.assert_array_equal(np.unique(mesh.zones), [11, 12, 13])


def test_quarter_domain_volumes_and_boundary_areas(mesh):
    cut = 5 / 16
    aperture = 0.5**2 - cut**2 / 2
    zone_volumes = np.bincount(mesh.zones, weights=mesh.volumes)
    np.testing.assert_allclose(
        zone_volumes[[Zone.UPSTREAM, Zone.CHANNEL, Zone.DOWNSTREAM]], [1.5, aperture, 1.5]
    )
    np.testing.assert_array_equal(np.unique(mesh.volumes), np.array([0.5, 1]) / 16**3)
    assert len(mesh.cells) == 13_392
    areas = np.bincount(mesh.tags, weights=np.linalg.norm(mesh.area_vectors, axis=1))
    wall = 2 * (0.5 - cut) + np.sqrt(2) * cut
    expected = {
        FaceTag.INLET: 1,
        FaceTag.PITCH_SYMMETRY: 6,
        FaceTag.CENTER_SYMMETRY: 7,
        FaceTag.MEMBRANE: 2 * (1 - aperture),
        FaceTag.CHANNEL_WALL: wall,
        FaceTag.END_WALL: 1,
    }
    for tag, area in expected.items():
        np.testing.assert_allclose(areas[tag], area)
    assert np.all(mesh.area_vectors[mesh.tags == FaceTag.INLET, 0] < 0)
    assert np.all(mesh.area_vectors[mesh.tags == FaceTag.END_WALL, 0] > 0)
    assert np.all(mesh.area_vectors[mesh.tags == FaceTag.PITCH_SYMMETRY, 1:] >= 0)
    assert np.all(mesh.area_vectors[mesh.tags == FaceTag.CENTER_SYMMETRY, 1:] <= 0)


def test_shared_faces_close_every_cell_and_point_outwards(mesh):
    internal = mesh.tags == FaceTag.INTERIOR
    np.testing.assert_array_equal(mesh.neighbor == -1, ~internal)
    assert len({tuple(sorted(face)) for face in mesh.faces}) == len(mesh.faces)
    balance = np.zeros_like(mesh.centers)
    np.add.at(balance, mesh.owner, mesh.area_vectors)
    np.add.at(balance, mesh.neighbor[internal], -mesh.area_vectors[internal])
    np.testing.assert_allclose(balance, 0, atol=1e-15)

    # For triangles the repeated last vertex leaves the polygon area unchanged.
    ids = [face if len(face) == 4 else (*face, face[-1]) for face in mesh.faces]
    a, b, c, d = mesh.points[ids].transpose(1, 0, 2)
    normal = np.cross(c - a, d - b) / 2
    np.testing.assert_allclose(mesh.area_vectors, normal)
    assert np.all(np.sum((a - mesh.centers[mesh.owner]) * normal, axis=1) > 0)
    towards_neighbor = mesh.centers[mesh.neighbor[internal]] - a[internal]
    assert np.all(np.sum(towards_neighbor * normal[internal], axis=1) > 0)


def test_msh_export_uses_only_boundary_surfaces_and_volume_cells(mesh, tmp_path):
    path = tmp_path / "channel.msh"
    write_msh(mesh, path)
    lines = path.read_text(encoding="ascii").splitlines()
    # Keep physical names paired with the IDs exported in previous runs.
    assert lines[lines.index("$PhysicalNames") + 1 : lines.index("$EndPhysicalNames")] == [
        "9",
        '2 1 "AH_external"',
        '2 2 "AB_EF_mid_pitch_symmetry"',
        '2 3 "HG_center_symmetry"',
        '2 4 "BC_DE_membrane_faces"',
        '2 5 "CD_channel_walls"',
        '2 6 "FG_end_wall"',
        '3 11 "upstream"',
        '3 12 "channel"',
        '3 13 "downstream"',
    ]
    start = lines.index("$Elements") + 1
    count = len(mesh.cells) + np.count_nonzero(mesh.tags)
    assert int(lines[start]) == len(lines[start + 1 : -1]) == count
    assert lines[-1] == "$EndElements"
    tags = [int(line.split()[3]) for line in lines[start + 1 : -1]]
    np.testing.assert_array_equal(tags, np.r_[mesh.zones, mesh.tags[mesh.tags != FaceTag.INTERIOR]])


@pytest.mark.parametrize("resolution", [0, -16, 8, 16.5])
def test_invalid_resolution(resolution):
    with pytest.raises(ValueError, match="multiple of 16"):
        build_channel_mesh(resolution)
