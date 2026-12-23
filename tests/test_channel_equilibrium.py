"""Check field-wise plateau conditions, the local probe, and restart fidelity."""

import numpy as np
import pytest

from gas_relaxation.grids.channel import build_channel_mesh
from gas_relaxation.postprocessing.equilibrium import ERRORS, RIGHT_DENSITY, converged, measure
from gas_relaxation.solvers.channel import FreeMolecularTransport, SymmetricChannel
from gas_relaxation.solvers.filling import BALANCE_COLUMNS, restore, save_state, write_balance


def history():
    return [
        {
            "t": t,
            "n_right": 0.9995 + t * 1e-5,
            "density_error": 6e-4,
            "temperature_error": 2e-5,
            "max_speed": 2e-4,
        }
        for t in range(11)
    ]


@pytest.mark.parametrize("key", ERRORS)
def test_all_fields_must_pass_at_every_time(key):
    rows = history()
    assert converged(rows)
    assert not converged(rows[:-1])
    rows[2][key] = 1.1e-3
    assert not converged(rows)


def test_window_rejects_missing_time_and_transient_mean_excursion():
    rows = history()
    rows[1]["t"] = 0.5
    assert not converged(rows)
    rows = history()
    rows[5]["n_right"] = 0.9999
    assert not converged(rows)


def test_filling_balance_includes_dilute_half():
    mesh = build_channel_mesh(16)
    n = np.where(mesh.centers[:, 0] < 0.5, 1.0, RIGHT_DENSITY)
    row = measure(0, mesh, n, np.zeros_like(mesh.centers), np.ones_like(n), net=0.0)
    expected = mesh.volumes.sum() * (1 + RIGHT_DENSITY) / 2
    assert row["particles"] == pytest.approx(expected, rel=0, abs=1e-15)
    assert abs(row["residual"]) < 1e-15


def test_corner_at_membrane_and_mass_balance():
    mesh = build_channel_mesh(16)
    n = np.ones_like(mesh.volumes)
    u = np.zeros_like(mesh.centers)
    temp = n.copy()
    corner = np.all(mesh.centers == [1 + 1 / 32, 1 - 1 / 32, 1 - 1 / 32], axis=1)
    assert corner.sum() == 1
    n[corner], u[corner], temp[corner] = 0.8, [-0.03, 0.04, 0.0], 1.1
    net = mesh.volumes @ n - mesh.volumes.sum() * (1 + RIGHT_DENSITY) / 2
    row = measure(9, mesh, n, u, temp, net)
    assert row["n_corner"] == 0.8 and row["ux_corner"] == -0.03
    assert row["pressure_corner"] == pytest.approx(0.88)
    assert row["max_speed"] == pytest.approx(0.05)
    assert row["density_error"] == pytest.approx(0.2)
    with pytest.raises(ArithmeticError, match="balance"):
        measure(9, mesh, n, u, temp, net + 1e-6)


def test_distribution_and_diagnostics_survive_restart(tmp_path):
    solver = FreeMolecularTransport(build_channel_mesh(16), nodes=4)
    dt = 0.95 * solver.dt_limit
    first = SymmetricChannel(solver, dt, right_density=RIGHT_DENSITY)
    first.advance(3)
    saved = tmp_path / "restart.npz"
    rows = [dict.fromkeys(BALANCE_COLUMNS, 0)]
    rows[0]["n_right"] = RIGHT_DENSITY
    rows[0]["net_in_AH"] = 0.001
    save_state(saved, first, rows)
    second = SymmetricChannel(solver, dt, right_density=RIGHT_DENSITY)
    with pytest.raises(ValueError, match="parameters"):
        restore(saved, SymmetricChannel(solver, 0.8 * dt, right_density=RIGHT_DENSITY))
    with pytest.raises(ValueError, match="parameters"):
        restore(saved, SymmetricChannel(solver, dt))
    recovered = restore(saved, second)
    assert rows == recovered and recovered[-1]["net_in_AH"] == 0.001
    write_balance(tmp_path / "fine.csv", recovered)
    assert (tmp_path / "fine.csv").read_text().splitlines()[0] == ",".join(BALANCE_COLUMNS)
    np.testing.assert_array_equal(first.g, second.g)
    np.testing.assert_array_equal(first.g, second.scratch)
    first.advance(3)
    second.advance(3)
    np.testing.assert_array_equal(first.g, second.g)


@pytest.mark.parametrize("grid", [{"nodes": 6, "cutoff": 5}, {"nodes": 4, "cutoff": 4}, {}])
def test_restart_rejects_changed_or_legacy_momentum_grid(tmp_path, grid):
    solver = FreeMolecularTransport(build_channel_mesh(16), nodes=4)
    state = SymmetricChannel(solver, solver.dt_limit)
    archive = tmp_path / "restart.npz"
    np.savez(
        archive,
        g=state.g,
        dt=state.dt,
        right_density=state.right_density,
        resolution=solver.mesh.resolution,
        history=np.zeros((1, len(BALANCE_COLUMNS))),
        **grid,
    )
    with pytest.raises(ValueError, match="grid parameters"):
        restore(archive, state)
