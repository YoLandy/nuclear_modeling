"""Checks for the small positive right-hand density and plotted slices."""

import numpy as np
import pytest

from gas_relaxation.grids.channel import build_channel_mesh
from gas_relaxation.postprocessing.sections import add_background, diagonal_velocity, longitudinal
from gas_relaxation.solvers.channel import FreeMolecularTransport


@pytest.mark.parametrize("eps", [1e-7, 0.25, 1.0])
def test_mixed_fields_include_drift_energy(eps):
    solver = FreeMolecularTransport(build_channel_mesh(), nodes=8)
    # Nonzero drift, near-vacuum with comparable background, and pure vacuum.
    beam = (solver.grid.points[:, 0] > 0).astype(float)
    g = np.stack([beam, 2e-7 * beam, np.zeros_like(beam)])
    before = solver.fields(g)
    expected = solver.fields(eps + (1 - eps) * g)
    n, u, temp = add_background(
        before.density,
        before.velocity,
        before.temperature,
        eps,
        equilibrium_temperature=solver.equilibrium_temperature,
    )
    np.testing.assert_allclose(n, expected.density, atol=0, rtol=1e-13)
    np.testing.assert_allclose(u, expected.velocity, atol=1e-13, rtol=0)
    np.testing.assert_allclose(temp, expected.temperature, atol=2e-13, rtol=0)
    assert temp[-1] == solver.equilibrium_temperature


def test_dilute_cells_are_visible_and_solid_is_masked():
    mesh = build_channel_mesh()
    n = np.where(mesh.centers[:, 0] < 0.5, 1.0, 1e-7)[None, :]
    data = {
        "resolution": 16,
        "centers": mesh.centers,
        "density": n,
        "temperature": np.ones_like(n),
        "velocity": np.zeros((*n.shape, 3)),
    }
    frame = longitudinal(data, threshold=0)[0]
    fluid = np.isfinite(frame[0])
    assert fluid.sum() == 1792
    assert (frame[0] == 1e-7).sum() == 896
    assert (frame[1, fluid] == 1).all()
    assert (frame[2:, fluid] == 0).all()
    assert np.isnan(frame[:, ~fluid]).all()


@pytest.mark.parametrize("resolution", [16, 32])
def test_diagonal_intersection_distinguishes_prisms_and_projects_velocity(resolution):
    c = build_channel_mesh(resolution).centers
    x, r, ux, ur = diagonal_velocity(c, c)
    assert len(x) == resolution * 3 // 2
    assert len(r) == resolution + (resolution == 16)
    assert np.all(np.diff(r) > 0)
    np.testing.assert_allclose(ux, np.broadcast_to(x, ux.shape))
    np.testing.assert_allclose(ur, np.broadcast_to(r[:, None], ux.shape))


def test_vacuum_only_masks_undefined_fields():
    mesh = build_channel_mesh()
    n = (mesh.centers[:, 0] < 0.5)[None, :].astype(float)
    data = {
        "resolution": mesh.resolution,
        "centers": mesh.centers,
        "density": n,
        "temperature": np.ones_like(n),
        "velocity": np.zeros((*n.shape, 3)),
    }
    frame = longitudinal(data)[0]
    vacuum = frame[0] == 0
    assert vacuum.any()
    assert np.isnan(frame[1:, vacuum]).all()
    assert np.isfinite(frame[1:, frame[0] > 0]).all()
