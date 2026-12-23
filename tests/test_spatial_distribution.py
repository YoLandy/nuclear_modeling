from dataclasses import replace

import numpy as np
import pytest

from gas_relaxation import Distribution, SpatialDistribution
from gas_relaxation.diagnostics import moments
from gas_relaxation.grids.channel import build_channel_mesh
from gas_relaxation.solvers.channel import FreeMolecularTransport, SymmetricChannel


@pytest.fixture(scope="module")
def solver():
    return FreeMolecularTransport(build_channel_mesh(), nodes=4)


def test_local_moments_match_channel_fields_across_moving_front(solver):
    state = solver.initial_distribution()
    i = np.flatnonzero(state.mesh.centers[:, 0] > 0.5)[0]
    assert moments(state.cell(i)).concentration == 0

    solver.advance(state, solver.dt_limit)
    fields = solver.fields(state)
    local = state.cell(i)
    assert isinstance(local, Distribution)
    assert local.grid is state.reference.grid
    assert local.species is state.reference.species
    np.testing.assert_array_equal(local.values, state.g[i] * state.reference.values)

    m = moments(local)
    n, u = fields.density[i], fields.velocity[i]
    assert 0 < n < 1 and u[0] > 0
    np.testing.assert_allclose(m.concentration, n, rtol=1e-13)
    np.testing.assert_allclose(m.momentum, n * u, atol=1e-14)
    np.testing.assert_allclose(m.energy, n * (3 * fields.temperature[i] + u @ u) / 2, rtol=1e-13)


def test_cell_edits_are_explicit_and_local(solver):
    state = solver.initial_distribution(right_density=0.25)
    expected = solver.initial(right_density=0.25)
    local = state.cell(42)
    local.values[::2] *= 0.5
    np.testing.assert_array_equal(state.g, expected)
    state.update_cell(42, local)
    expected[42, ::2] *= 0.5
    np.testing.assert_array_equal(state.g, expected)

    # A separately built grid with the same nodes is compatible.
    other = Distribution.maxwellian(replace(local.species, concentration=0.3))
    state.update_cell(42, other)
    np.testing.assert_allclose(state.g[42], 0.3, rtol=1e-14)


def test_invalid_cells_and_distributions_leave_state_intact(solver):
    state = solver.initial_distribution()
    local = state.cell(0)
    for i in (-1, len(state.g)):
        with pytest.raises(IndexError):
            state.cell(i)
        with pytest.raises(IndexError):
            state.update_cell(i, local)

    species = local.species
    other_grid = replace(species.grid, cutoff=3.0)
    for invalid in (
        Distribution.maxwellian(replace(species, grid=other_grid)),
        Distribution.maxwellian(replace(species, mass=2.0)),
        replace(local, values=local.values[:-1]),
    ):
        with pytest.raises(ValueError):
            state.update_cell(0, invalid)
    local.values *= 0.5
    for value in (-1.0, np.nan, np.inf, np.finfo(float).max):
        local.values[-1] = value
        with pytest.raises(ValueError):
            state.update_cell(0, local)
    np.testing.assert_array_equal(state.g, solver.initial())


def test_spatial_distribution_requires_matching_shape_and_positive_reference(solver):
    state = solver.initial_distribution()
    with pytest.raises(ValueError):
        SpatialDistribution(state.mesh, state.reference, state.g[:-1])
    with pytest.raises(ValueError):
        SpatialDistribution(state.mesh, state.reference, state.g.astype(np.float32))
    zero = replace(state.reference, values=np.zeros_like(state.reference.values))
    with pytest.raises(ValueError):
        SpatialDistribution(state.mesh, zero, state.g)


def test_same_array_shape_is_not_enough_to_mix_velocity_grids(solver):
    state = FreeMolecularTransport(solver.mesh, nodes=4, cutoff=3.0).initial_distribution()
    with pytest.raises(ValueError, match="reference"):
        solver.fields(state)
    with pytest.raises(ValueError, match="reference"):
        solver.advance(state, solver.dt_limit)


def test_expanded_distribution_is_independent_after_buffer_swap(solver):
    reduced = SymmetricChannel(solver, solver.dt_limit, right_density=1e-7)
    reduced.advance(1)
    state = reduced.expand_distribution()
    assert isinstance(state, SpatialDistribution)
    assert state.mesh is solver.mesh
    np.testing.assert_array_equal(state.g, reduced.expand())
    assert not np.shares_memory(state.g, reduced.g)
    assert not np.shares_memory(state.g, reduced.scratch)
    reduced.advance(1)
    solver.advance(state, solver.dt_limit)
    np.testing.assert_allclose(state.g, reduced.expand(), rtol=0, atol=1e-14)
