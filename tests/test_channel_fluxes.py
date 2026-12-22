"""Control cases for the two half-range number currents and their 3D lines."""

import numpy as np

from examples.channel.flux_viewer import interpolate, trace
from gas_relaxation.diagnostics import channel_moments as moments
from gas_relaxation.grids.channel import build_channel_mesh
from gas_relaxation.grids.velocity import maxwell_rule
from gas_relaxation.postprocessing.fluxes import currents, fg_flux
from gas_relaxation.solvers.channel import FreeMolecularTransport


def test_stationary_maxwellian_has_two_opposed_nonzero_currents():
    rule = maxwell_rule(4)
    g = np.ones((1, len(rule.weights)))
    plus, minus = currents(g, rule)
    expected = np.array([[1 / np.sqrt(2 * np.pi), 0.0, 0.0]])
    np.testing.assert_allclose(plus, expected, atol=1e-14)
    np.testing.assert_allclose(minus, -expected, atol=1e-14)


def test_currents_reconstruct_all_three_momentum_components():
    rule = maxwell_rule(3)
    g = np.random.default_rng(145).random((7, len(rule.weights)))
    plus, minus = currents(g, rule)
    fields = moments(g, rule)
    assert np.all(plus[:, 0] > 0) and np.all(minus[:, 0] < 0)
    np.testing.assert_allclose(
        plus + minus, fields.density[:, None] * fields.velocity, rtol=0, atol=1e-14
    )
    positive = rule.points[:, 0] > 0
    np.testing.assert_allclose(
        plus, (g[:, positive] * rule.weights[positive]) @ rule.points[positive], rtol=0, atol=1e-14
    )


def test_wall_normal_flux_cancels_even_with_unequal_currents_in_last_cell():
    rule = maxwell_rule(3)
    solver = FreeMolecularTransport(build_channel_mesh(16), rule)
    g = np.random.default_rng(78).random((3, len(rule.weights)))
    g[:, rule.points[:, 0] < 0] = 0.0
    plus, minus = currents(g, rule)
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


def test_flux_example_and_viewer_without_precomputed_archives(tmp_path):
    from examples.channel.flux_viewer import write_viewer
    from examples.channel.fluxes import run

    run(tmp_path, order=2, duration=0.05, interval=0.05)
    archive = tmp_path / "fields.npz"
    with np.load(archive) as data:
        np.testing.assert_array_equal(data["times"], [0, 0.05])
        np.testing.assert_allclose(data["fg_toward"], data["fg_away"], atol=1e-14)
        solver = FreeMolecularTransport(build_channel_mesh(), maxwell_rule(2))
        full = solver.initial(right_density=1e-7)
        solver.advance(full, 0.05)
        fields = moments(full, solver.rule)
        expected = fields.velocity * fields.density[:, None]
        np.testing.assert_allclose(
            data["forward"][-1] + data["backward"][-1], expected, atol=1e-14, rtol=0
        )
    page = tmp_path / "flux.html"
    write_viewer(archive, page)
    html = page.read_text(encoding="utf-8")
    assert "__FRAMES__" not in html and "4³ скоростей" in html
