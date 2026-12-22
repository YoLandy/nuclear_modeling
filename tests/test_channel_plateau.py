"""Compare the long-run reduction with the full finite-volume step."""

import numpy as np
import pytest

from examples.channel.fluxes import run as run_fluxes
from examples.channel.run import run as run_fields
from gas_relaxation.grids.channel import DOWNSTREAM, build_channel_mesh
from gas_relaxation.postprocessing.equilibrium import plateau
from gas_relaxation.solvers.channel import FreeMolecularTransport, SymmetricChannel
from gas_relaxation.solvers.filling import BALANCE_COLUMNS, solve_filling


@pytest.fixture(scope="module")
def solver():
    return FreeMolecularTransport(build_channel_mesh(), nodes=4)


def test_symmetry_matches_all_cells_and_inlet(solver):
    dt = 0.05 / np.ceil(0.05 / solver.dt_limit)
    reduced = SymmetricChannel(solver, dt)
    g = solver.initial()
    np.testing.assert_array_equal(g, reduced.expand())
    # Advance far enough to encounter walls, the exit and the two symmetry planes.
    for _ in range(20):
        steps, net = solver.advance(g, 0.05)
        added = reduced.advance(steps)
        np.testing.assert_allclose(added, net, atol=5e-15, rtol=0)
    assert net > 1e-6
    np.testing.assert_allclose(g, reduced.expand(), atol=1e-13, rtol=0)
    n = (reduced.g @ solver.weights)[reduced.mapping]
    np.testing.assert_allclose(n, g @ solver.weights, atol=1e-13, rtol=0)


def test_total_deficit_bounds_future_right_deficit(solver):
    dt = 0.9 * solver.dt_limit
    reduced = SymmetricChannel(solver, dt)
    weights = solver.mesh.volumes
    right = solver.mesh.zones == DOWNSTREAM
    deficit = float(weights[solver.mesh.centers[:, 0] > 0.5].sum())
    for _ in range(10):
        added = reduced.advance(35)
        assert added >= -1e-14
        deficit -= added
        n = (reduced.g @ solver.weights)[reduced.mapping]
        assert n.max() <= 1 + 1e-13
        np.testing.assert_allclose(weights @ (1 - n), deficit, atol=1e-13, rtol=0)
        right_shortfall = 1 - np.average(n[right], weights=weights[right])
        assert right_shortfall <= deficit / weights[right].sum() + 1e-13


def test_symmetric_solver_rejects_unstable_step(solver):
    with pytest.raises(ValueError, match="CFL"):
        SymmetricChannel(solver, 1.01 * solver.dt_limit)


def test_plateau_requires_nearness_and_small_change_over_whole_window():
    assert not plateau([1.0] * 10)
    assert not plateau([0.93] * 20)
    assert not plateau(np.linspace(0.9991, 0.9999, 11))
    assert not plateau([0.9998] * 5 + [0.9989] + [0.9998] * 5)
    assert plateau([0.3] + list(np.linspace(0.9997, 0.99985, 11)))


def test_rejected_runs_leave_filling_checkpoint_resumable(tmp_path):
    with pytest.raises(RuntimeError, match="before reaching"):
        solve_filling(tmp_path, nodes=4, cutoff=3.0, limit=1)
    saved = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    for run in (run_fluxes, run_fields):
        with pytest.raises(FileExistsError, match="--output"):
            run(tmp_path, nodes=4, cutoff=3.0, resolution=16, duration=0.05, interval=0.05)
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == saved

    with pytest.raises(RuntimeError, match="before reaching"):
        solve_filling(tmp_path, nodes=4, cutoff=3.0, limit=2, resume=True)
    with np.load(tmp_path / "restart.npz") as data:
        np.testing.assert_array_equal(data["history"][:, 0], [0, 1, 2])


@pytest.mark.parametrize("name", ["balance.csv", "fields.npz", "restart.npz", "uniform.msh"])
def test_partial_output_is_protected_before_any_write(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"previous run")
    with pytest.raises(FileExistsError, match=name):
        run_fields(tmp_path, nodes=4, resolution=16, duration=0.05, interval=0.05)
    if name != "uniform.msh":
        with pytest.raises(FileExistsError, match=name):
            run_fluxes(tmp_path, nodes=4, duration=0.05, interval=0.05)
        with pytest.raises(FileExistsError, match=name):
            solve_filling(tmp_path, nodes=4, limit=1)
    assert list(tmp_path.iterdir()) == [path]
    assert path.read_bytes() == b"previous run"


def test_flux_checkpoint_cannot_resume_a_filling_run(tmp_path):
    run_fluxes(tmp_path, nodes=4, duration=0.05, interval=0.05)
    with pytest.raises(ValueError, match="history"):
        solve_filling(tmp_path, nodes=4, limit=1, resume=True)


@pytest.mark.parametrize("stop, end", [(1, 2), (6, 7)])
def test_resumed_run_matches_uninterrupted(tmp_path, stop, end):
    split = tmp_path / "split"
    full = tmp_path / "full"
    for output, limit, resume in [(split, stop, False), (split, end, True), (full, end, False)]:
        with pytest.raises(RuntimeError, match="before reaching"):
            solve_filling(output, nodes=4, cutoff=3.0, limit=limit, resume=resume)
    with np.load(split / "fields.npz") as a, np.load(full / "fields.npz") as b:
        assert a["nodes"] == 4 and a["cutoff"] == 3.0
        for field in ("times", "density", "temperature", "velocity"):
            np.testing.assert_array_equal(a[field], b[field])
    with np.load(split / "restart.npz") as a, np.load(full / "restart.npz") as b:
        assert a["nodes"] == 4 and a["cutoff"] == 3.0
        np.testing.assert_array_equal(a["g"], b["g"])
        np.testing.assert_allclose(a["history"], b["history"], atol=1e-14, rtol=0)
    a, b = [
        np.loadtxt(folder / "balance.csv", delimiter=",", skiprows=1) for folder in (split, full)
    ]
    np.testing.assert_allclose(a, b, atol=1e-14, rtol=0)
    # The initial gas is thermal on the chosen discrete grid, even at coarse resolution.
    assert b[0, BALANCE_COLUMNS.index("temperature_error")] < 1e-13


@pytest.mark.parametrize("right_density", [0.0, 1e-7])
def test_reduced_fields_match_full_moments(solver, right_density):
    state = SymmetricChannel(solver, solver.time_step(), right_density=right_density)
    state.advance(20)
    reduced = state.fields()
    full = solver.fields(state.expand())
    for key in ("density", "temperature", "velocity"):
        np.testing.assert_allclose(getattr(reduced, key), getattr(full, key), atol=2e-13, rtol=0)
