import numpy as np
import pytest

from gas_relaxation.grids.channel import GROUPS, build_channel_mesh


@pytest.fixture(scope="module")
def mesh():
    return build_channel_mesh()


def test_quarter_domain_volumes_and_boundary_areas(mesh):
    cut = 5 / 16
    aperture = 0.5**2 - cut**2 / 2
    zone_volumes = np.bincount(mesh.zones, weights=mesh.volumes)
    np.testing.assert_allclose(zone_volumes[11:], [1.5, aperture, 1.5])
    np.testing.assert_array_equal(np.unique(mesh.volumes), np.array([0.5, 1]) / 16**3)
    assert len(mesh.cells) == 13_392
    areas = np.bincount(mesh.tags, weights=np.linalg.norm(mesh.area_vectors, axis=1))
    wall = 2 * (0.5 - cut) + np.sqrt(2) * cut
    np.testing.assert_allclose(areas[1:], [1, 6, 7, 2 * (1 - aperture), wall, 1])
    assert np.all(mesh.area_vectors[mesh.tags == 1, 0] < 0)
    assert np.all(mesh.area_vectors[mesh.tags == 6, 0] > 0)
    assert np.all(mesh.area_vectors[mesh.tags == 2, 1:] >= 0)
    assert np.all(mesh.area_vectors[mesh.tags == 3, 1:] <= 0)


def test_shared_faces_close_every_cell_and_point_outwards(mesh):
    internal = mesh.tags == 0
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
    mesh.write_msh(path)
    lines = path.read_text(encoding="ascii").splitlines()
    for tag, (dimension, name) in GROUPS.items():
        assert f'{dimension} {tag} "{name}"' in lines
    start = lines.index("$Elements") + 1
    count = len(mesh.cells) + np.count_nonzero(mesh.tags)
    assert int(lines[start]) == len(lines[start + 1 : -1]) == count
    assert lines[-1] == "$EndElements"
    tags = [int(line.split()[3]) for line in lines[start + 1 : -1]]
    np.testing.assert_array_equal(tags, np.r_[mesh.zones, mesh.tags[mesh.tags != 0]])


@pytest.mark.parametrize("resolution", [0, -16, 8, 16.5])
def test_invalid_resolution(resolution):
    with pytest.raises(ValueError, match="multiple of 16"):
        build_channel_mesh(resolution)
