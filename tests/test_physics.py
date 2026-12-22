"""Physical checks for the homogeneous relaxation problem."""

from dataclasses import replace

import numpy as np
import pytest

from gas_relaxation import GridSpec, SimulationConfig, Species, simulate
from gas_relaxation.diagnostics import Moments

GAS_A = Species(1, 0.4, 2, -0.6, GridSpec((18, 20, 22), 5.8))
GAS_B = Species(2, 0.6, 0.9, 0.55, GridSpec((24, 20, 22), 7.2))
RELAXATION = SimulationConfig(
    GAS_A,
    GAS_B,
    steps=200,
    samples=6000,
    dt=0.025,
    record_every=1,
    seed=5,
    include_self_collisions=True,
)


def temperature(species: Species, moments: Moments) -> float:
    momentum = np.asarray(moments.momentum)
    mass_density = species.mass * moments.concentration
    thermal_energy = moments.energy - (momentum @ momentum) / (2 * mass_density)
    return float(2 * thermal_energy / (3 * moments.concentration))


@pytest.mark.parametrize("include_self_collisions", [False, True], ids=["cross", "combined"])
def test_common_maxwellian_is_stationary(include_self_collisions):
    # In equilibrium both species have the same temperature and bulk velocity,
    # with different momentum widths set by their masses.
    config = replace(
        RELAXATION,
        species_a=replace(GAS_A, temperature=1.15, drift_x=0.36),
        species_b=replace(GAS_B, temperature=1.15, drift_x=0.36),
        steps=25,
        samples=8000,
        dt=0.005,
        seed=5,
        include_self_collisions=include_self_collisions,
    )
    result = simulate(config, capture_distributions=True)
    initial = result.distribution_history[0]
    for frame in result.distribution_history[1:]:
        np.testing.assert_allclose(frame.a, initial.a, rtol=1e-12, atol=2e-15)
        np.testing.assert_allclose(frame.b, initial.b, rtol=1e-12, atol=2e-15)


def test_relaxation_approaches_equilibrium_from_conserved_moments():
    result = simulate(RELAXATION, capture_distributions=True)
    initial, final = result.history[0], result.history[-1]
    momentum = np.add(initial.a.momentum, initial.b.momentum)
    concentration = initial.a.concentration + initial.b.concentration
    mass_density = GAS_A.mass * initial.a.concentration + GAS_B.mass * initial.b.concentration
    assert momentum[0] > 0.1
    equilibrium_velocity = momentum / mass_density
    thermal_energy = initial.total_energy - (momentum @ momentum) / (2 * mass_density)
    equilibrium_temperature = 2 * thermal_energy / (3 * concentration)

    for gas, state in ((GAS_A, final.a), (GAS_B, final.b)):
        velocity = np.asarray(state.momentum) / (gas.mass * state.concentration)
        np.testing.assert_allclose(velocity, equilibrium_velocity, rtol=0, atol=8e-3)
        assert temperature(gas, state) == pytest.approx(equilibrium_temperature, abs=0.02, rel=0)

    for row, frame in zip(result.history, result.distribution_history, strict=True):
        assert row.a.concentration == pytest.approx(initial.a.concentration, abs=5e-13, rel=0)
        assert row.b.concentration == pytest.approx(initial.b.concentration, abs=5e-13, rel=0)
        assert row.total_energy == pytest.approx(initial.total_energy, abs=5e-13, rel=0)
        np.testing.assert_allclose(
            np.add(row.a.momentum, row.b.momentum), momentum, rtol=0, atol=5e-13
        )
        for values in (frame.a, frame.b):
            assert np.isfinite(values).all()
            assert values.min() >= 0

    h_changes = np.diff([row.total_h for row in result.history])
    assert final.total_h < initial.total_h
    assert h_changes.max() <= 5e-12


def test_temperature_history_is_stable_under_numerical_refinement():
    config = replace(RELAXATION, steps=120, dt=0.01, samples=8000, record_every=10, seed=7)
    reference = simulate(config)
    reference_temperature = [
        (temperature(GAS_A, row.a), temperature(GAS_B, row.b)) for row in reference.history
    ]
    assert reference_temperature[0][0] - reference_temperature[-1][0] > 0.3

    for refined_config in (
        replace(config, steps=240, dt=0.005, record_every=20),
        replace(config, samples=16_000),
        replace(
            config,
            species_a=replace(GAS_A, grid=replace(GAS_A.grid, shape=(22, 24, 26))),
            species_b=replace(GAS_B, grid=replace(GAS_B.grid, shape=(28, 24, 26))),
        ),
    ):
        refined = simulate(refined_config)
        np.testing.assert_allclose(
            [row.time for row in refined.history],
            [row.time for row in reference.history],
            rtol=0,
            atol=1e-14,
        )
        np.testing.assert_allclose(
            [(temperature(GAS_A, row.a), temperature(GAS_B, row.b)) for row in refined.history],
            reference_temperature,
            rtol=0,
            atol=0.015,
        )
