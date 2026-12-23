from dataclasses import replace

import numpy as np
import pytest

from gas_relaxation import GridSpec, SimulationConfig, simulate


def test_default_initial_moments_match_the_reference_log():
    result = simulate(SimulationConfig(steps=0))
    initial = result.history[0]
    assert len(result.history) == 1
    assert initial.a.concentration == pytest.approx(1 / 3)
    assert initial.b.concentration == pytest.approx(2 / 3)
    assert initial.total_energy == pytest.approx(1.8022320400182674, abs=1e-13, rel=0)
    assert initial.total_h == pytest.approx(-5.557723781584178, abs=1e-12, rel=0)


def test_run_conserves_moments_and_records_the_final_step():
    cfg = SimulationConfig(steps=19, samples=24_000, record_every=5, seed=7)
    result = simulate(cfg)
    assert [row.step for row in result.history] == [0, 5, 10, 15, 19]
    assert result.history[-1].time == pytest.approx(19 * cfg.dt)
    assert result.history[-1].total_updates > 0
    initial = result.history[0]
    momentum = np.add(initial.a.momentum, initial.b.momentum)
    for row in result.history:
        np.testing.assert_allclose(
            [row.a.concentration, row.b.concentration], [1 / 3, 2 / 3], atol=5e-13, rtol=0
        )
        np.testing.assert_allclose(
            np.add(row.a.momentum, row.b.momentum), momentum, atol=5e-13, rtol=0
        )
        assert row.total_energy == pytest.approx(initial.total_energy, abs=5e-13, rel=0)
    assert result.history[-1].total_h < initial.total_h
    for state in (result.a, result.b):
        assert np.all(np.isfinite(state.values))
        assert state.values.min() >= 0


def test_seed_reproduces_run_on_unequal_rectangular_grids():
    config = SimulationConfig(steps=3, samples=4_000, record_every=1, seed=19)
    config = replace(config, species_a=replace(config.species_a, grid=GridSpec((10, 14, 12), 3)))
    first, second = simulate(config), simulate(config)
    assert first.history == second.history
    assert first.history[-1].total_updates > 0
    assert first.history[0].total_energy == pytest.approx(
        first.history[-1].total_energy, abs=5e-13, rel=0
    )
    np.testing.assert_array_equal(first.a.values, second.a.values)
    np.testing.assert_array_equal(first.b.values, second.b.values)


def test_distribution_history_retains_independent_states_at_recorded_steps():
    config = SimulationConfig(steps=5, samples=8000, record_every=2)
    result = simulate(config, capture_distributions=True)
    frames = result.distribution_history
    assert [frame.step for frame in frames] == [row.step for row in result.history] == [0, 2, 4, 5]
    assert np.any(frames[0].a != frames[-1].a)
    assert all(not np.shares_memory(frame.a, result.a.values) for frame in frames)
    assert all(not np.shares_memory(frame.b, result.b.values) for frame in frames)
    np.testing.assert_array_equal(frames[-1].a, result.a.values)
    np.testing.assert_array_equal(frames[-1].b, result.b.values)


def test_pre_refactor_imports_resolve_to_the_same_implementations():
    from gas_relaxation.integral import advance as old_cross
    from gas_relaxation.plotting import plot_history as old_plot
    from gas_relaxation.projection import project as old_project
    from gas_relaxation.self_collisions import advance_self as old_self
    from gas_relaxation.simulation import simulate as old_simulate

    from gas_relaxation.collisions.cross import advance as advance_cross
    from gas_relaxation.collisions.projection import project
    from gas_relaxation.collisions.self import advance_self
    from gas_relaxation.postprocessing.plotting import plot_history

    assert old_cross is advance_cross
    assert old_self is advance_self
    assert old_project is project
    assert old_plot is plot_history
    assert old_simulate is simulate


def test_combined_result_is_independent_of_numba_threads():
    import numba

    threads = numba.get_num_threads()
    cfg = SimulationConfig(steps=4, samples=17_000, seed=83, include_self_collisions=True)
    try:
        numba.set_num_threads(1)
        serial = simulate(cfg)
    finally:
        numba.set_num_threads(threads)
    parallel = simulate(cfg)
    assert serial.history == parallel.history
    np.testing.assert_array_equal(serial.a.values, parallel.a.values)
    np.testing.assert_array_equal(serial.b.values, parallel.b.values)
