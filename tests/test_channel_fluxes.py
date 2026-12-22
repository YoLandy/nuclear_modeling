"""Control cases for the two half-range number currents and their 3D lines."""

import numpy as np
import pytest

from examples.channel.flux_viewer import interpolate, trace
from gas_relaxation.grids.channel import build_channel_mesh
from gas_relaxation.postprocessing.fluxes import currents, fg_flux
from gas_relaxation.solvers.channel import FreeMolecularTransport


@pytest.fixture(scope="module")
def solver():
    return FreeMolecularTransport(build_channel_mesh(), nodes=8, cutoff=5.0)


def test_stationary_maxwellian_has_two_opposed_nonzero_currents(solver):
    g = np.ones((1, len(solver.weights)))
    plus, minus = currents(g, solver)
    # In equilibrium the two transverse sums cancel in the normalization.
    vx = (np.arange(8) + 0.5) * (10 / 8) - 5
    flux = np.average(np.maximum(vx, 0), weights=np.exp(-0.5 * vx**2))
    expected = np.array([[flux, 0.0, 0.0]])
    np.testing.assert_allclose(plus, expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(minus, -expected, rtol=0, atol=1e-14)


def test_currents_reconstruct_all_three_momentum_components(solver):
    g = np.random.default_rng(145).random((7, len(solver.weights)))
    plus, minus = currents(g, solver)
    fields = solver.fields(g)
    assert np.all(plus[:, 0] > 0) and np.all(minus[:, 0] < 0)
    np.testing.assert_allclose(
        plus + minus, fields.density[:, None] * fields.velocity, rtol=0, atol=1e-14
    )
    positive = solver.grid.points[:, 0] > 0
    expected = (g[:, positive] * solver.weights[positive]) @ solver.grid.points[positive]
    np.testing.assert_allclose(plus, expected, rtol=0, atol=1e-14)


def test_wall_normal_flux_cancels_even_with_unequal_currents_in_last_cell(solver):
    g = np.random.default_rng(78).random((3, len(solver.weights)))
    g[:, solver.grid.points[:, 0] < 0] = 0.0
    plus, minus = currents(g, solver)
    toward, away = fg_flux(solver, g)
    np.testing.assert_allclose(toward, plus[:, 0], rtol=0, atol=1e-14)
    np.testing.assert_allclose(away, toward, rtol=0, atol=1e-14)
    assert np.all(away > 0) and np.all(minus == 0)


def test_wall_trace_and_direction_of_integrated_lines():
    r = 16
    field = np.full((4 * r + 1, r, r, 3), [-0.7, 0.04, 0.02])
    field[-1] = [-1.0, 0.0, 0.0]
    np.testing.assert_allclose(interpolate(field, 2.5, 0.5, 0.4, True), [-1.0, 0.0, 0.0])
    np.testing.assert_allclose(
        interpolate(field, 2.5 - 0.5 / r, 0.5, 0.4, True), [-0.7, 0.04, 0.02]
    )
    returned = trace(field, 0.5, 0.4, True)
    np.testing.assert_allclose(returned[0], [2.5, 0.5, 0.4, 1.0])
    assert np.all(np.diff(returned[:, 0]) < 0)
    assert returned[-1, 0] == 1 + 0.5 / r

    field[:-1] = [1.0, 0.1, -0.05]
    toward = trace(field[:-1], 0.5, 0.4, False)
    x, y, z, length = toward.T
    assert np.all(np.diff(x) > 0) and x[-1] == 2.5
    np.testing.assert_allclose(y, 0.5 + 0.1 * (x - 2.5), rtol=0, atol=1e-13)
    np.testing.assert_allclose(z, 0.4 - 0.05 * (x - 2.5), rtol=0, atol=1e-13)
    np.testing.assert_allclose(length, np.sqrt(1 + 0.1**2 + 0.05**2))


def test_vacuum_has_no_half_range_lines():
    field = np.zeros((64, 16, 16, 3))
    assert not len(trace(field, 0.5, 0.4, False))


def test_fluxes_and_fields_use_the_same_output_interval_for_stepping(tmp_path):
    from examples.channel.fluxes import run as run_fluxes
    from examples.channel.run import run as run_fields

    # At this CFL a single 0.25 interval takes 84 steps, five 0.05 intervals take 85.
    params = {
        "nodes": 4,
        "cutoff": 5.0,
        "resolution": 16,
        "right_density": 1e-7,
        "duration": 0.25,
        "interval": 0.25,
    }
    run_fields(tmp_path / "fields", **params)
    run_fluxes(tmp_path / "fluxes", **params)
    with (
        np.load(tmp_path / "fields/fields.npz") as fields,
        np.load(tmp_path / "fluxes/fields.npz") as fluxes,
    ):
        np.testing.assert_array_equal(fields["times"], fluxes["times"])
        np.testing.assert_allclose(
            fluxes["forward"] + fluxes["backward"],
            fields["density"][..., None] * fields["velocity"],
            rtol=0,
            atol=1e-13,
        )
        assert fields["dt"] == fluxes["dt"] == 0.25 / 84


def test_flux_example_and_viewer_without_precomputed_archives(tmp_path):
    from examples.channel.flux_viewer import write_viewer
    from examples.channel.fluxes import run

    run(tmp_path, nodes=4, cutoff=4.0, duration=0.05, interval=0.05)
    archive = tmp_path / "fields.npz"
    with np.load(archive) as data:
        assert data["nodes"] == 4 and data["cutoff"] == 4.0
        np.testing.assert_array_equal(data["times"], [0, 0.05])
        np.testing.assert_allclose(data["fg_toward"], data["fg_away"], atol=1e-14)
        solver = FreeMolecularTransport(build_channel_mesh(), nodes=4, cutoff=4.0)
        full = solver.initial(right_density=1e-7)
        solver.advance(full, 0.05)
        fields = solver.fields(full)
        expected = fields.velocity * fields.density[:, None]
        np.testing.assert_allclose(
            data["forward"][-1] + data["backward"][-1], expected, atol=1e-14, rtol=0
        )
    with np.load(tmp_path / "restart.npz") as saved:
        assert saved["nodes"] == 4 and saved["cutoff"] == 4.0
    page = tmp_path / "flux.html"
    write_viewer(archive, page)
    html = page.read_text(encoding="utf-8")
    assert "__FRAMES__" not in html and "4³ скоростей" in html
