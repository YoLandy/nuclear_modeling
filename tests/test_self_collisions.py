from dataclasses import replace

import numpy as np
import pytest

from gas_relaxation import GridSpec, SimulationConfig, Species, simulate
from gas_relaxation.collisions import sample_collisions, sampleable_nodes
from gas_relaxation.collisions.self import apply_self_transfers, cutoff_mask, project_pairs
from gas_relaxation.model import Distribution


def test_two_point_projection_conserves_momentum_and_energy():
    gas = Species(2, 1, 1, 0, GridSpec((12, 14, 16), 5))
    state = Distribution.maxwellian(gas)
    allowed = sampleable_nodes(state)
    batch = sample_collisions(state, state, allowed, allowed, 1000, np.random.default_rng(31))
    projected = project_pairs(state.grid, batch, inside_cutoff=cutoff_mask(state.grid))
    mask = projected.valid
    weight = projected.upper_weight[mask]
    assert np.any((0 < weight) & (weight < 1))
    assert np.all((0 <= weight) & (weight <= 1))
    outgoing = state.grid.points[projected.nodes[mask]]
    incoming_a = state.grid.points[batch.incoming_a[mask]]
    incoming_b = state.grid.points[batch.incoming_b[mask]]
    incoming_total = incoming_a + incoming_b
    np.testing.assert_allclose(outgoing[:, 0] + outgoing[:, 1], incoming_total, atol=2e-14, rtol=0)
    np.testing.assert_allclose(outgoing[:, 2] + outgoing[:, 3], incoming_total, atol=2e-14, rtol=0)
    energy = (outgoing**2).sum(axis=2)
    assert np.all(energy <= gas.grid.cutoff**2)
    interpolated = (1 - weight) * (energy[:, 0] + energy[:, 1]) + weight * (
        energy[:, 2] + energy[:, 3]
    )
    np.testing.assert_allclose(
        interpolated, (incoming_a**2 + incoming_b**2).sum(axis=1), atol=5e-14, rtol=0
    )


def test_self_update_checks_all_contributions_to_a_shared_node_together():
    values = np.array([0.15, 1, 1, 1, 1])
    incoming = np.array([0])
    assert (
        apply_self_transfers(
            values, incoming, incoming, np.array([[1, 2, 3, 4]]), np.array([0.5]), np.array([0.1])
        )
        == 0
    )
    np.testing.assert_array_equal(values, [0.15, 1, 1, 1, 1])

    values[0] = 0.18
    mass_before = values.sum()
    assert (
        apply_self_transfers(
            values, incoming, incoming, np.array([[0, 1, 2, 3]]), np.array([0.5]), np.array([0.1])
        )
        == 1
    )
    assert values[0] == pytest.approx(0.03)
    assert values.sum() == pytest.approx(mass_before)


def test_combined_mode_relaxes_two_different_gases_with_all_three_channels():
    grid = GridSpec((24, 24, 24), 6.84)
    a, b = Species(1, 0.5, 2, 0, grid), Species(2, 0.5, 1, 0, grid)
    config = SimulationConfig(
        a,
        b,
        steps=15,
        samples=20_000,
        dt=1e-3,
        record_every=1,
        seed=0,
        include_self_collisions=True,
    )
    result = simulate(config)
    initial, final = result.history[0], result.history[-1]
    assert min(final.updates_aa, final.updates_bb, final.updates_ab) > 0
    assert final.a.energy < initial.a.energy
    assert final.b.energy > initial.b.energy
    assert final.total_h < initial.total_h
    for row in result.history:
        assert row.a.concentration == pytest.approx(0.5, abs=5e-13, rel=0)
        assert row.b.concentration == pytest.approx(0.5, abs=5e-13, rel=0)
        assert row.total_energy == pytest.approx(initial.total_energy, abs=5e-13, rel=0)
        np.testing.assert_allclose(
            np.add(row.a.momentum, row.b.momentum), [0, 0, 0], atol=5e-13, rtol=0
        )
    assert min(result.a.values.min(), result.b.values.min()) >= 0


def test_single_gas_can_relax_two_symmetric_peaks():
    grid = GridSpec((16, 16, 16), 5)
    a = Species(1, 1, 1, 1.7, grid, symmetric_peaks=True)
    config = SimulationConfig(
        a,
        replace(a, concentration=0),
        steps=15,
        samples=6000,
        dt=1e-3,
        record_every=5,
        seed=3,
        include_self_collisions=True,
    )
    result = simulate(config)
    initial, final = result.history[0], result.history[-1]
    assert final.updates_aa > 0
    assert final.updates_ab == final.updates_bb == 0
    assert final.a.h < initial.a.h
    for row in result.history:
        assert row.a.concentration == pytest.approx(1, abs=5e-13, rel=0)
        assert row.b.concentration == 0
        assert row.a.energy == pytest.approx(initial.a.energy, abs=5e-13, rel=0)
        np.testing.assert_allclose(row.a.momentum, initial.a.momentum, atol=5e-13, rtol=0)
