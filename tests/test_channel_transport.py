from types import SimpleNamespace

import numpy as np
import pytest

from gas_relaxation import solve_channel
from gas_relaxation.grids.channel import FaceTag, Zone, build_channel_mesh
from gas_relaxation.grids.momentum import GridSpec
from gas_relaxation.model import Distribution, Species
from gas_relaxation.solvers.channel import FreeMolecularTransport, SymmetricChannel


@pytest.fixture(scope="module")
def solver():
    return FreeMolecularTransport(build_channel_mesh(), nodes=4)


def test_numpy_200_column_indices_count_each_face_once(monkeypatch):
    unique = np.unique

    def column_inverse(*args, **kwargs):
        result = unique(*args, **kwargs)
        if kwargs.get("axis") == 0 and kwargs.get("return_inverse"):
            rows, inverse = result
            return rows, inverse.reshape(-1, 1)
        return result

    # Use one unit cube so an accidental outer product stays small.
    mesh = SimpleNamespace(
        volumes=np.ones(1),
        owner=np.zeros(6, dtype=int),
        neighbor=np.full(6, -1),
        tags=np.full(6, FaceTag.END_WALL),
        area_vectors=np.vstack((np.eye(3), -np.eye(3))),
    )
    monkeypatch.setattr(np, "unique", column_inverse)
    channel = FreeMolecularTransport(mesh, nodes=4)
    assert channel.faces.kind.shape == (6,)
    assert channel.faces.shape_id.shape == (1,)
    np.testing.assert_allclose(channel.rates.loss_rate[0], np.abs(channel.grid.points).sum(axis=1))


@pytest.mark.parametrize("nodes,cutoff", [(16, 5.0), (24, 5.0), (8, 3.0)])
def test_channel_uses_relaxation_nodes_and_maxwellian_weights(solver, nodes, cutoff):
    channel = FreeMolecularTransport(solver.mesh, nodes=nodes, cutoff=cutoff)
    gas = Species(1.0, 1.0, 1.0, 0.0, GridSpec((nodes,) * 3, cutoff))
    bath = Distribution.maxwellian(gas)
    v, w = channel.grid.points, channel.weights
    np.testing.assert_array_equal(v, bath.grid.points)
    np.testing.assert_array_equal(w, bath.values * bath.grid.cell_volume)
    np.testing.assert_allclose(w.sum(), 1.0, atol=1e-14, rtol=0)
    np.testing.assert_allclose(w @ v, 0, atol=1e-14)
    for axis, index in enumerate(channel.mirror):
        reflected = v.copy()
        reflected[:, axis] *= -1
        np.testing.assert_allclose(v[index], reflected, atol=2e-15, rtol=0)
        np.testing.assert_allclose(w[index], w, atol=1e-16, rtol=0)
        np.testing.assert_array_equal(index[index], np.arange(nodes**3))


@pytest.mark.parametrize("nodes", [4, 16, 24])
def test_isotropic_bath_and_one_way_flux_match_1d_midpoint_rule(solver, nodes):
    channel = FreeMolecularTransport(solver.mesh, nodes=nodes)
    x = (np.arange(nodes) + 0.5) * (10 / nodes) - 5
    weights = np.exp(-(x**2) / 2)
    weights /= weights.sum()
    temperature = weights @ (x * x)
    flux = weights @ np.maximum(x, 0)
    v, w = channel.grid.points, channel.weights
    np.testing.assert_allclose(v.T @ (w[:, None] * v), temperature * np.eye(3), rtol=0, atol=2e-13)
    np.testing.assert_allclose(channel.equilibrium_temperature, temperature, rtol=0, atol=1e-14)
    np.testing.assert_allclose(w @ np.maximum(v, 0), flux, rtol=0, atol=2e-14)
    if nodes >= 16:
        assert abs(temperature - 1) < 1.5e-5
        assert abs(flux * np.sqrt(2 * np.pi) - 1) < (0.017 if nodes == 16 else 0.0074)


@pytest.mark.parametrize("nodes", [2, 3, 5, 8.5])
def test_channel_requires_even_grid(solver, nodes):
    with pytest.raises(ValueError, match="even"):
        FreeMolecularTransport(solver.mesh, nodes=nodes)


@pytest.mark.parametrize("cutoff", [0, -1, np.inf, np.nan])
def test_channel_rejects_invalid_cutoff(solver, cutoff):
    with pytest.raises(ValueError, match="cutoff"):
        FreeMolecularTransport(solver.mesh, cutoff=cutoff)


def test_initial_partition_bisects_only_the_channel(solver):
    mesh = solver.mesh
    density = solver.initial(right_density=0.25)[:, 0]
    assert np.all(density[mesh.zones == Zone.UPSTREAM] == 1.0)
    assert np.all(density[mesh.zones == Zone.DOWNSTREAM] == 0.25)
    channel = mesh.zones == Zone.CHANNEL
    # Each half of the channel contains an equal volume at its reservoir density.
    for value in (1.0, 0.25):
        assert mesh.volumes[channel & (density == value)].sum() == mesh.volumes[channel].sum() / 2


def test_initial_thermal_state_and_vacuum(solver):
    state = solver.fields(solver.initial())
    filled = solver.mesh.centers[:, 0] < 0.5
    np.testing.assert_allclose(state.density, filled)
    np.testing.assert_allclose(state.velocity[filled], 0.0, atol=1e-14)
    np.testing.assert_allclose(
        state.temperature[filled], solver.equilibrium_temperature, rtol=0, atol=1e-12
    )
    assert np.isnan(state.velocity[~filled]).all()
    assert np.isnan(state.temperature[~filled]).all()


def test_rarefied_right_half_has_bath_temperature_and_no_drift(solver):
    state = solver.fields(solver.initial(right_density=1e-7))
    expected = np.where(solver.mesh.centers[:, 0] < 0.5, 1.0, 1e-7)
    np.testing.assert_allclose(state.density, expected, rtol=1e-13, atol=0)
    np.testing.assert_allclose(state.velocity, 0.0, atol=1e-14)
    np.testing.assert_allclose(
        state.temperature, solver.equilibrium_temperature, rtol=0, atol=1e-12
    )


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
    actual_number = np.sum(solver.mesh.volumes * (gas @ solver.weights))
    np.testing.assert_allclose(actual_number, initial_number + influx, rtol=0, atol=1e-13)


def test_rarefied_run_keeps_vacuum_output_separate(tmp_path, solver):
    from examples.channel.run import OUTPUT, run

    args = {"nodes": 4, "resolution": 16, "interval": 0.05, "duration": 0.05, "right_density": 1e-7}
    with pytest.raises(ValueError, match="separate"):
        run(OUTPUT, **args)
    run(tmp_path, **args)
    with np.load(tmp_path / "fields.npz") as data:
        assert float(data["right_density"]) == 1e-7
        assert int(data["nodes"]) == 4 and float(data["cutoff"]) == 5
        np.testing.assert_allclose(
            data["temperature"][0], solver.equilibrium_temperature, atol=1e-12, rtol=0
        )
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


def test_cold_start_inlet_flux_matches_discrete_half_space(solver):
    # The only external source has unit area, n=1, T=1 and zero drift.
    g = np.zeros_like(solver.initial())
    dt = solver.dt_limit
    _, incoming = solver.advance(g, dt)
    flux = solver.weights @ np.maximum(solver.grid.points[:, 0], 0)
    np.testing.assert_allclose(incoming, dt * flux, rtol=1e-12, atol=0)
    np.testing.assert_allclose(solver.mesh.volumes @ (g @ solver.weights), incoming)
    assert not g[:, solver.grid.points[:, 0] < 0].any()


def test_nonuniform_distribution_preserves_number_except_at_ah(solver):
    rng = np.random.default_rng(1234)
    g = rng.uniform(size=solver.initial().shape)
    mass = solver.mesh.volumes @ (g @ solver.weights)
    steps, added = solver.advance(g, 5 * solver.dt_limit)
    assert steps == 5
    assert 0 <= g.min() <= g.max() <= 1 + 1e-13
    np.testing.assert_allclose(
        solver.mesh.volumes @ (g @ solver.weights), mass + added, rtol=0, atol=5e-14
    )


def test_boundary_traces_against_face_flux_formula(solver):
    """Use an independent face-by-face update with physical area vectors."""
    mesh = solver.mesh
    v = solver.grid.points
    weights = solver.weights
    dt = solver.dt_limit * 0.75
    g = np.random.default_rng(730).random(solver.initial().shape)
    result = g.copy()
    solver.advance(result, dt)
    # Check one cell on each of AH, both kinds of symmetry, all walls and
    # separately a diagonal prism with a diffuse face.
    selected = [np.flatnonzero(mesh.tags == tag)[0] for tag in FaceTag if tag != FaceTag.INTERIOR]
    diagonal = (mesh.tags == FaceTag.CHANNEL_WALL) & (
        np.count_nonzero(mesh.area_vectors, axis=1) == 2
    )
    selected.append(np.flatnonzero(diagonal)[0])
    for i in mesh.owner[selected]:
        expected = g[i].copy()
        for face in np.flatnonzero((mesh.owner == i) | (mesh.neighbor == i)):
            owned = mesh.owner[face] == i
            area = mesh.area_vectors[face] * (1 if owned else -1)
            normal = area / np.linalg.norm(area)
            s = v @ normal
            tag = mesh.tags[face]
            if tag == FaceTag.INTERIOR:
                trace = g[mesh.neighbor[face] if owned else mesh.owner[face]]
            elif tag == FaceTag.INLET:
                trace = 1
            elif tag in (FaceTag.PITCH_SYMMETRY, FaceTag.CENTER_SYMMETRY):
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
    expected = dt * mesh.resolution * np.maximum(solver.grid.points[:, 0], 0)
    np.testing.assert_allclose(g[first_empty], np.broadcast_to(expected, g[first_empty].shape))
    assert not g[mesh.centers[:, 0] > 0.5 + 1 / mesh.resolution].any()


@pytest.mark.parametrize("symmetric", [False, True])
def test_initial_balance_includes_dilute_half(solver, symmetric):
    dt = solver.time_step()
    result = solve_channel(
        solver, duration=dt, interval=dt, right_density=1e-7, symmetric=symmetric
    )
    initial = result.balance[0]
    half_volume = solver.mesh.volumes.sum() / 2
    expected = half_volume * (1 + 1e-7)
    assert initial.particles == pytest.approx(expected, rel=0, abs=1e-15)
    assert abs(initial.residual) < 1e-15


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
        assert abs(sample.residual) < 1e-14
        expected = solver.fields(g)
        for key in ("density", "velocity", "temperature"):
            np.testing.assert_array_equal(getattr(result.fields, key)[i], getattr(expected, key))


def test_invalid_sampling_leaves_previous_output_intact(tmp_path):
    from examples.channel.run import run

    path = tmp_path / "balance.csv"
    path.write_text("previous run")
    with pytest.raises(ValueError, match="multiple"):
        run(tmp_path, nodes=4, resolution=16, interval=0.05, duration=0.075)
    assert path.read_text() == "previous run"


@pytest.mark.parametrize("right_density", [0.0, 1e-7])
def test_symmetric_output_matches_full_channel(solver, right_density):
    options = {"duration": 0.3, "interval": 0.1, "right_density": right_density}
    full = solve_channel(solver, **options)
    recorded = []
    reduced = solve_channel(solver, symmetric=True, on_sample=recorded.append, **options)
    assert recorded == reduced.balance
    np.testing.assert_array_equal(reduced.times, full.times)
    np.testing.assert_allclose(reduced.balance, full.balance, atol=1e-12, rtol=0)
    for name in ("density", "velocity", "temperature"):
        np.testing.assert_allclose(
            getattr(reduced.fields, name), getattr(full.fields, name), atol=1e-12, rtol=0
        )


def test_rounded_cfl_step_is_safe_for_both_channel_modes(solver):
    channel = FreeMolecularTransport(solver.mesh, nodes=4, cutoff=4.0)
    # The quotient rounds to exactly five, but dividing back exceeds the limit.
    interval = 5 * channel.dt_limit
    options = {"duration": interval, "interval": interval, "right_density": 1e-7}
    reduced = solve_channel(channel, symmetric=True, **options)
    full = solve_channel(channel, **options)
    sample = reduced.balance[-1]
    assert sample.steps == full.balance[-1].steps == 6
    assert sample.dt == full.balance[-1].dt == channel.time_step(interval)
    assert sample.dt <= channel.dt_limit
    assert sample.steps * sample.dt == pytest.approx(interval)
    np.testing.assert_allclose(reduced.fields.density, full.fields.density, atol=1e-13, rtol=0)


@pytest.mark.parametrize("symmetric", [False, True])
def test_both_channel_modes_reject_underflowed_maxwellian(solver, symmetric):
    channel = FreeMolecularTransport(solver.mesh, nodes=4, cutoff=40.0)
    assert channel.reference.values.min() == 0
    with pytest.raises(ValueError, match="positive reference"):
        solve_channel(channel, duration=0.001, interval=0.001, symmetric=symmetric)
