import numpy as np

from gas_relaxation.solvers import shock_wave
from gas_relaxation.solvers.shock_wave import (
    ShockCheckpoint,
    advance_shock_transport,
    solve_shock_wave,
)


def test_shock_transport_uses_fixed_inflow_at_each_boundary():
    values = np.full((8, 2), 0.5)
    values[:2] = (2.0, 4.0)
    values[-2:] = (1.0, 3.0)
    advanced, _ = advance_shock_transport(values, np.empty_like(values), np.array([0.4, -0.4]))
    np.testing.assert_array_equal(advanced[:2], values[:2])
    np.testing.assert_array_equal(advanced[-2:], values[-2:])
    np.testing.assert_allclose(advanced[2:-2], [(1.1, 0.5), (0.5, 0.5), (0.5, 0.5), (0.5, 1.5)])


def test_shock_relaxes_the_initial_jump_and_conserves_collision_moments(monkeypatch):
    settings = {"cells": 12, "half_length": 2.0, "duration": 0.08, "samples": 2_000, "seed": 4}
    result = solve_shock_wave(**settings)
    initial, final = result.history[0], result.history[-1]
    np.testing.assert_allclose(
        initial.density[[0, -1]], [[0.5, 0.5], [8 / 7, 8 / 7]], atol=1e-13, rtol=0
    )
    np.testing.assert_allclose(
        initial.temperature[[0, -1]], [[1, 1], [133 / 64, 133 / 64]], atol=1e-6, rtol=0
    )
    assert np.max(np.abs(final.density - initial.density)) > 0.01
    assert np.isfinite(final.temperature).all()
    assert np.min(final.temperature) > 0.0
    assert result.collision_balance_error < 1e-11

    # Transport alone also smooths the jump. Isolate the effect of collisions on each gas.
    monkeypatch.setattr(shock_wave, "_relax_interior", lambda *args: None)
    transport_only = solve_shock_wave(**settings).history[-1]
    difference = np.abs(final.temperature - transport_only.temperature)
    assert np.all(difference.max(axis=0) > 0.01)


def test_shock_resume_matches_uninterrupted_distributions_and_rng(tmp_path):
    settings = {"cells": np.int64(8), "half_length": 2.0, "samples": np.int64(1000), "seed": 3}
    first = solve_shock_wave(duration=0.1, **settings)
    path = tmp_path / "checkpoint.npz"
    first.checkpoint.save(path)
    resumed = solve_shock_wave(duration=0.1, checkpoint=ShockCheckpoint.load(path))
    uninterrupted = solve_shock_wave(duration=0.2, **settings)

    assert resumed.history[0].time == first.history[-1].time
    assert resumed.steps == uninterrupted.steps
    for actual, expected in zip(
        resumed.checkpoint.values, uninterrupted.checkpoint.values, strict=True
    ):
        np.testing.assert_array_equal(actual, expected)
    assert resumed.checkpoint.rng_state == uninterrupted.checkpoint.rng_state
