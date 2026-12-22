import numpy as np
import pytest

from gas_relaxation import solve_channel
from gas_relaxation.diagnostics import channel_moments
from gas_relaxation.grids.channel import build_channel_mesh
from gas_relaxation.grids.velocity import maxwell_rule
from gas_relaxation.solvers.channel import FreeMolecularTransport, SymmetricChannel


@pytest.fixture(scope="module")
def solver():
    return FreeMolecularTransport(build_channel_mesh(), maxwell_rule(2))


def test_half_space_quadrature_and_mirrored_nodes():
    rule = maxwell_rule(8)
    v, w = rule.points, rule.weights
    np.testing.assert_allclose(w.sum(), 1.0, atol=1e-14)
    np.testing.assert_allclose(w @ v, 0, atol=1e-14)
    np.testing.assert_allclose(v.T @ (w[:, None] * v), np.eye(3), atol=1e-12)
    np.testing.assert_allclose(w @ np.maximum(v, 0), 1 / np.sqrt(2 * np.pi), atol=1e-12)
    for a, index in enumerate(rule.mirror):
        reflected = v.copy()
        reflected[:, a] *= -1
        np.testing.assert_array_equal(v[index], reflected)
        np.testing.assert_array_equal(w[index], w)


def test_initial_thermal_state_and_vacuum(solver):
    state = channel_moments(solver.initial(), solver.rule)
    filled = solver.mesh.centers[:, 0] < 0.5
    np.testing.assert_allclose(state.density, filled)
    np.testing.assert_allclose(state.velocity[filled], 0.0, atol=1e-14)
    np.testing.assert_allclose(state.temperature[filled], 1.0, atol=1e-12)
    assert np.isnan(state.velocity[~filled]).all()
    assert np.isnan(state.temperature[~filled]).all()


def test_rarefied_right_half_has_unit_temperature_and_no_drift(solver):
    state = channel_moments(solver.initial(right_density=1e-7), solver.rule)
    expected = np.where(solver.mesh.centers[:, 0] < 0.5, 1.0, 1e-7)
    np.testing.assert_allclose(state.density, expected, rtol=1e-13, atol=0)
    np.testing.assert_allclose(state.velocity, 0.0, atol=1e-14)
    np.testing.assert_allclose(state.temperature, 1.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("bad", [-1e-7, np.inf, np.nan])
def test_invalid_right_density(solver, bad):
    with pytest.raises(ValueError, match="density"):
        solver.initial(right_density=bad)


def test_rarefied_gas_matches_superposition_and_balance(solver):
    eps = 1e-7
    vacuum = solver.initial()
    gas = solver.initial(right_density=eps)
    _, influx = solver.advance(gas, 0.4)
    _, reference_influx = solver.advance(vacuum, 0.4)
    np.testing.assert_allclose(gas, eps + (1 - eps) * vacuum, rtol=1e-13, atol=1e-20)
    np.testing.assert_allclose(influx, (1 - eps) * reference_influx, atol=1e-14)
    initial_number = solver.mesh.volumes.sum() * (1 + eps) / 2
    actual_number = np.sum(solver.mesh.volumes * (gas @ solver.rule.weights))
    np.testing.assert_allclose(actual_number, initial_number + influx, rtol=0, atol=1e-13)


def test_rarefied_run_keeps_vacuum_output_separate(tmp_path):
    from examples.channel.run import OUTPUT, run

    args = {"order": 2, "resolution": 16, "interval": 0.05, "duration": 0.05, "right_density": 1e-7}
    with pytest.raises(ValueError, match="separate"):
        run(OUTPUT, **args)
    run(tmp_path, **args)
    with np.load(tmp_path / "fields.npz") as data:
        assert float(data["right_density"]) == 1e-7
        np.testing.assert_allclose(data["temperature"][0], 1.0, atol=1e-12, rtol=0)
        assert np.isfinite(data["temperature"]).all()
    balance = np.genfromtxt(tmp_path / "balance.csv", delimiter=",", names=True)
    np.testing.assert_allclose(balance["n_right_mean"][0], 1e-7, rtol=1e-13, atol=0)
    np.testing.assert_allclose(balance["residual"], 0.0, atol=1e-12)


def test_reduced_restart_preserves_incoming_half_and_right_density(solver):
    dt = solver.dt_limit * 0.9
    state = SymmetricChannel(solver, dt, right_density=1e-7)
    full = solver.initial(right_density=1e-7)
    np.testing.assert_array_equal(state.expand(), full)
    state.advance(2)
    saved = state.g.copy()
    state.g.fill(np.nan)
    state.scratch.fill(np.nan)
    state.restore(saved)
    state.advance(1)
    assert solver.advance(full, 3 * dt)[0] == 3
    np.testing.assert_allclose(state.expand(), full, rtol=0, atol=1e-14)


def test_reduced_restart_rejects_incompatible_distribution(solver):
    state = SymmetricChannel(solver, solver.dt_limit)
    with pytest.raises(ValueError, match="shape"):
        state.restore(state.g[:-1])
    saved = state.g.copy()
    saved[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        state.restore(saved)
    with pytest.raises(ValueError, match="step count"):
        state.advance(-1)


def test_thermal_equilibrium_survives_all_boundaries(solver):
    g = np.ones_like(solver.initial())
    steps, influx = solver.advance(g, 3.5 * solver.dt_limit)
    assert steps == 4
    assert abs(influx) < 1e-14
    np.testing.assert_allclose(g, 1.0, rtol=0, atol=1e-13)


def test_cold_start_inlet_flux_is_analytic(solver):
    # The only external source has unit area, n=1, T=1 and zero drift.
    g = np.zeros_like(solver.initial())
    dt = solver.dt_limit
    _, incoming = solver.advance(g, dt)
    np.testing.assert_allclose(incoming, dt / np.sqrt(2 * np.pi), rtol=1e-12)
    np.testing.assert_allclose(solver.mesh.volumes @ (g @ solver.rule.weights), incoming)
    assert not g[:, solver.rule.points[:, 0] < 0].any()


def test_nonuniform_distribution_preserves_number_except_at_ah(solver):
    rng = np.random.default_rng(1234)
    g = rng.uniform(size=solver.initial().shape)
    mass = solver.mesh.volumes @ (g @ solver.rule.weights)
    steps, added = solver.advance(g, 5 * solver.dt_limit)
    assert steps == 5
    assert 0 <= g.min() <= g.max() <= 1 + 1e-13
    np.testing.assert_allclose(
        solver.mesh.volumes @ (g @ solver.rule.weights), mass + added, rtol=0, atol=5e-14
    )


def test_boundary_traces_against_face_flux_formula(solver):
    """Use an independent face-by-face update with physical area vectors."""
    mesh = solver.mesh
    v = solver.rule.points
    weights = solver.rule.weights
    dt = solver.dt_limit * 0.75
    g = np.random.default_rng(730).random(solver.initial().shape)
    result = g.copy()
    solver.advance(result, dt)
    # Check one cell on each of AH, both kinds of symmetry, all walls and
    # separately a diagonal prism with a diffuse face.
    selected = [np.flatnonzero(mesh.tags == tag)[0] for tag in range(1, 7)]
    diagonal = (mesh.tags == 5) & (np.count_nonzero(mesh.area_vectors, axis=1) == 2)
    selected.append(np.flatnonzero(diagonal)[0])
    for i in mesh.owner[selected]:
        expected = g[i].copy()
        for face in np.flatnonzero((mesh.owner == i) | (mesh.neighbor == i)):
            owned = mesh.owner[face] == i
            area = mesh.area_vectors[face] * (1 if owned else -1)
            normal = area / np.linalg.norm(area)
            s = v @ normal
            tag = mesh.tags[face]
            if tag == 0:
                trace = g[mesh.neighbor[face] if owned else mesh.owner[face]]
            elif tag == 1:
                trace = 1
            elif tag in (2, 3):
                reflected = v - 2 * s[:, None] * normal
                match = np.all(v[:, None] == reflected[None, :], axis=2)
                trace = g[i, np.argmax(match, axis=0)]
            else:
                trace = (weights @ (np.maximum(s, 0) * g[i])) / (weights @ np.maximum(-s, 0))
            flux = s * np.where(s > 0, g[i], trace)
            expected -= dt * np.linalg.norm(area) / mesh.volumes[i] * flux
        np.testing.assert_allclose(result[i], expected, atol=1e-14, rtol=0)


def test_first_step_across_partition(solver):
    mesh = solver.mesh
    g = solver.initial()
    dt = solver.dt_limit
    solver.advance(g, dt)
    # Only positive normal velocities cross into the first empty layer.
    first_empty = np.isclose(mesh.centers[:, 0], 0.5 + 0.5 / mesh.resolution)
    expected = dt * mesh.resolution * np.maximum(solver.rule.points[:, 0], 0)
    np.testing.assert_allclose(g[first_empty], np.broadcast_to(expected, g[first_empty].shape))
    assert not g[mesh.centers[:, 0] > 0.5 + 1 / mesh.resolution].any()


def test_channel_result_tracks_every_saved_time(solver):
    records = []
    result = solve_channel(
        solver, duration=0.1, interval=0.05, right_density=1e-7, on_sample=records.append
    )
    assert records == result.balance
    np.testing.assert_array_equal(result.times, [0.0, 0.05, 0.1])
    g = solver.initial(1e-7)
    steps = 0
    for i, sample in enumerate(records):
        if i:
            count, _ = solver.advance(g, 0.05)
            steps += count
        assert sample.t == result.times[i]
        assert sample.steps == steps
        assert abs(sample.residual) < 1e-12
        expected = channel_moments(g, solver.rule)
        for key in ("density", "velocity", "temperature"):
            np.testing.assert_array_equal(getattr(result.fields, key)[i], getattr(expected, key))


def test_invalid_sampling_leaves_previous_output_intact(tmp_path):
    from examples.channel.run import run

    path = tmp_path / "balance.csv"
    path.write_text("previous run")
    with pytest.raises(ValueError, match="multiple"):
        run(tmp_path, order=2, resolution=16, interval=0.05, duration=0.075)
    assert path.read_text() == "previous run"
