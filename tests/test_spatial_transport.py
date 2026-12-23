from itertools import pairwise
from math import pi

import numpy as np
import pytest

from gas_relaxation import GridSpec, Species, solve_periodic_transport
from gas_relaxation.model import Distribution
from gas_relaxation.transport.tvd import advance_tvd
from gas_relaxation.transport.upwind import advance_upwind

GAS = Species(1.5, 1.0, 0.9, 0.65, GridSpec((16, 6, 6), 6.0))
LENGTH = 2 * pi


@pytest.mark.parametrize("advance", [advance_upwind, advance_tvd], ids=["upwind", "tvd"])
def test_cfl_one_moves_each_velocity_in_its_own_direction(advance):
    values = np.arange(12, dtype=np.float64).reshape(6, 2)
    expected = np.column_stack((np.roll(values[:, 0], 1), np.roll(values[:, 1], -1)))
    actual, _ = advance(values, np.empty_like(values), np.array([1.0, -1.0]), 1)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("scheme", ["upwind", "tvd"])
def test_uniform_distribution_is_stationary(scheme):
    result = solve_periodic_transport(
        GAS, np.full(32, 1.4), length=LENGTH, times=[0, 0.8, 1.6], scheme=scheme
    )
    initial = 1.4 * Distribution.maxwellian(GAS).values
    np.testing.assert_allclose(
        result.final_distribution,
        np.broadcast_to(initial, result.final_distribution.shape),
        rtol=0,
        atol=2e-15,
    )
    for snapshot in result.snapshots:
        np.testing.assert_allclose(snapshot.density, 1.4, rtol=0, atol=2e-14)


@pytest.mark.parametrize("scheme", ["upwind", "tvd"])
def test_transport_preserves_integrated_moments_and_positivity(scheme):
    scales = np.r_[np.zeros(25), np.ones(25)]
    result = solve_periodic_transport(
        GAS, scales, length=LENGTH, times=[0, 0.7, 1.3], scheme=scheme
    )
    start = result.snapshots[0]
    for snapshot in result.snapshots:
        assert snapshot.minimum_distribution >= 0
        np.testing.assert_allclose(
            snapshot.particle_number, start.particle_number, rtol=0, atol=1e-13
        )
        np.testing.assert_allclose(snapshot.energy, start.energy, rtol=0, atol=1e-13)
        np.testing.assert_allclose(snapshot.momentum, start.momentum, rtol=0, atol=1e-13)
    assert np.isfinite(result.final_distribution).all()
    assert not np.allclose(start.density, result.snapshots[-1].density)


@pytest.mark.parametrize(("scheme", "minimum_ratio"), [("upwind", 1.7), ("tvd", 3.2)])
def test_periodic_wave_agrees_with_exact_transport_under_grid_refinement(scheme, minimum_ratio):
    thermal = Distribution.maxwellian(GAS)
    vx = thermal.grid.points[:, 0] / GAS.mass
    errors = []
    time, amplitude = 1.6, 0.3
    for cells in (32, 64, 128):
        dx = LENGTH / cells
        x = (np.arange(cells) + 0.5) * dx
        averaged_amplitude = amplitude * np.sinc(dx / (2 * pi))
        result = solve_periodic_transport(
            GAS, 1 + averaged_amplitude * np.cos(x), length=LENGTH, times=[0, time], scheme=scheme
        )
        phase = x[:, None] - time * vx[None, :]
        exact = (1 + averaged_amplitude * np.cos(phase)) * thermal.values[None, :]
        error = (
            np.mean(np.abs(result.final_distribution - exact)) * thermal.grid.cell_volume * len(vx)
        )
        errors.append(error)
    assert errors[-1] < 0.015
    assert all(coarse > minimum_ratio * fine for coarse, fine in pairwise(errors))


def test_tvd_sharp_profile_stays_bounded_and_variation_does_not_grow():
    values = np.zeros((40, 2))
    values[8:24, :] = [1.0, 2.0]
    scratch = np.empty_like(values)
    initial_mass = values.sum(axis=0)
    initial_maximum = values.max(axis=0)
    variation = np.abs(values - np.roll(values, 1, axis=0)).sum(axis=0)

    for _ in range(50):
        values, scratch = advance_tvd(values, scratch, np.array([0.75, -0.55]), 1)
        next_variation = np.abs(values - np.roll(values, 1, axis=0)).sum(axis=0)
        assert np.all(next_variation <= variation + 1e-13)
        assert np.all(values.min(axis=0) >= 0)
        assert np.all(values.max(axis=0) <= initial_maximum + 1e-13)
        np.testing.assert_allclose(values.sum(axis=0), initial_mass, rtol=0, atol=1e-13)
        variation = next_variation


@pytest.mark.parametrize("scheme", ["upwind", "tvd"])
def test_single_step_matches_exact_cell_averages_at_periodic_jump(scheme):
    # Piecewise constant jumps have zero minmod slope. One step integrates
    # the overlapping fractions of two translated cells exactly, including wrap-around.
    scales = np.array([1.0, 1.0, 0.25, 0.25, 0.25, 0.25])
    thermal = Distribution.maxwellian(GAS)
    vx = thermal.grid.points[:, 0] / GAS.mass
    dt = 0.8 / np.abs(vx).max()  # dx = 1
    result = solve_periodic_transport(GAS, scales, length=len(scales), times=[0, dt], scheme=scheme)
    donor = np.where(vx > 0, np.roll(scales, 1)[:, None], np.roll(scales, -1)[:, None])
    exact = scales[:, None] + np.abs(vx * dt) * (donor - scales[:, None])
    np.testing.assert_allclose(
        result.final_distribution, exact * thermal.values, rtol=1e-14, atol=0
    )


@pytest.mark.parametrize("cfl", [0, -0.2, 1.01, np.nan])
def test_rejects_invalid_cfl(cfl):
    with pytest.raises(ValueError, match="cfl"):
        solve_periodic_transport(GAS, [1, 1], length=1, times=[0], cfl=cfl)


@pytest.mark.parametrize("scheme,advance", [("upwind", advance_upwind), ("tvd", advance_tvd)])
def test_reduced_profiles_match_full_phase_space(scheme, advance):
    species = Species(1.25, 0.62, 1.1, 0.4, GridSpec((9, 5, 7), 4.0), symmetric_peaks=True)
    thermal = Distribution.maxwellian(species)
    grid = thermal.grid
    scales = np.random.default_rng(97).uniform(0.0, 1.5, 25)
    scales[8:14] = 0
    values = scales[:, None] * thermal.values
    vx = grid.points[:, 0] / species.mass
    dt = 0.7 / np.max(np.abs(vx))  # dx=1, one CFL-safe step per interval
    result = solve_periodic_transport(
        species, scales, length=len(scales), times=np.arange(9) * dt, scheme=scheme
    )
    for j, snapshot in enumerate(result.snapshots):
        if j:
            values, _ = advance(values, np.empty_like(values), vx * dt, 1)
        density = values.sum(axis=1) * grid.cell_volume
        np.testing.assert_allclose(snapshot.density, density, atol=2e-14, rtol=0)
        assert snapshot.minimum_distribution == pytest.approx(values.min(), abs=2e-14, rel=0)
    np.testing.assert_allclose(result.final_distribution, values, atol=2e-14, rtol=0)
