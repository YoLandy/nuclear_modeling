import numpy as np
import pytest

from gas_relaxation import Distribution, SimulationConfig
from gas_relaxation.collisions import (
    CollisionBatch,
    elastic_momenta,
    sample_collisions,
    sampleable_nodes,
)
from gas_relaxation.collisions.cross import advance, apply_transfers
from gas_relaxation.collisions.projection import project
from gas_relaxation.collisions.self import advance_self
from gas_relaxation.grids.momentum import GridSpec, MomentumGrid


def test_elastic_rotation_conserves_moments_and_deflection_angle():
    mass_a, mass_b = 1.0, 2.0
    pa = np.array([[0.2, 0.1, 0.5], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    pb = np.array([[-0.1, 0.2, 0.3], [0.0, 0.0, -0.5], [1e-3, 1e-4, -0.5]])
    theta = np.array([0.1, 0.8, 0.7])
    phi = np.array([2.0, 3.0, 4.0])
    qa, qb = elastic_momenta(pa, pb, mass_a, mass_b, theta, phi)

    np.testing.assert_allclose(qa + qb, pa + pb, atol=1e-14)
    before = (pa**2).sum(axis=1) / (2 * mass_a) + (pb**2).sum(axis=1) / (2 * mass_b)
    after = (qa**2).sum(axis=1) / (2 * mass_a) + (qb**2).sum(axis=1) / (2 * mass_b)
    np.testing.assert_allclose(after, before, atol=1e-14)
    incoming = pb / mass_b - pa / mass_a
    outgoing = qb / mass_b - qa / mass_a
    cos_angle = np.einsum("ij,ij->i", outgoing, incoming) / (incoming**2).sum(axis=1)
    np.testing.assert_allclose(cos_angle, np.cos(theta), atol=1e-14)


def test_projection_preserves_moments_with_different_axis_spacings():
    grid = MomentumGrid.from_spec(GridSpec((8, 10, 12), 4.0))
    rng = np.random.default_rng(3)
    points = rng.uniform(-2.9, 2.9, size=(100, 3))
    projection = project(grid, points)
    assert projection.valid.all()
    weights = projection.weights
    nodes = grid.points[projection.nodes]
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-14)
    np.testing.assert_allclose((nodes * weights[..., None]).sum(axis=1), points, atol=1e-14)
    np.testing.assert_allclose(
        ((nodes**2).sum(axis=2) * weights).sum(axis=1), (points**2).sum(axis=1), atol=1e-13
    )


def test_projection_keeps_exact_centre_and_rejects_edge_stencil():
    grid = MomentumGrid.from_spec(GridSpec((8, 8, 8), 4.0))
    centre = np.ravel_multi_index((3, 3, 3), grid.spec.shape)
    points = np.array([grid.points[centre], [3.95, 0, 0], [4.0, 0, 0], [np.nan, 0, 0]])
    projection = project(grid, points)
    assert projection.valid.tolist() == [True, False, False, False]
    assert projection.nodes[0, 0] == centre
    np.testing.assert_array_equal(projection.weights[0], [1, 0, 0, 0, 0])


def test_scatter_checks_net_change_when_incoming_node_is_in_stencil():
    stencil = np.arange(5).reshape(1, 5)
    weights = np.array([[0.75, 0.10, 0.10, 0.10, -0.05]])
    amount = np.array([0.2])
    a = np.array([0.08, 1, 1, 1, 1, 1])
    b = np.ones(6)
    start = a.sum(), b.sum()
    assert (
        apply_transfers(
            a, b, np.array([0]), np.array([5]), stencil, stencil, weights, weights, amount, amount
        )
        == 1
    )
    np.testing.assert_allclose((a.sum(), b.sum()), start, atol=1e-14)
    np.testing.assert_allclose(a[0], 0.03, atol=1e-14)

    a[4] = 0.205
    before_a, before_b = a.copy(), b.copy()
    assert (
        apply_transfers(
            a, b, np.array([4]), np.array([5]), stencil, stencil, weights, weights, amount, amount
        )
        == 0
    )
    np.testing.assert_array_equal(a, before_a)
    np.testing.assert_array_equal(b, before_b)


def test_mismatched_collision_batch_is_rejected_before_either_gas_changes():
    config = SimulationConfig()
    a = Distribution.maxwellian(config.species_a)
    b = Distribution.maxwellian(config.species_b)
    batch = sample_collisions(
        a, b, sampleable_nodes(a), sampleable_nodes(b), 1000, np.random.default_rng(81)
    )
    before_a, before_b = a.values.copy(), b.values.copy()
    # A single mask entry can broadcast against two rows and pair unrelated momenta.
    malformed = CollisionBatch(
        batch.incoming_a[:1], batch.incoming_b[:1], batch.outgoing_a[:1], batch.outgoing_b[[1, 0]]
    )
    with pytest.raises(ValueError, match="CollisionBatch"):
        advance(a, b, malformed, 1e-3)
    np.testing.assert_array_equal(a.values, before_a)
    np.testing.assert_array_equal(b.values, before_b)


@pytest.mark.parametrize("indices", [np.array([], dtype=int), np.array([-1]), np.array([0.5])])
def test_self_collisions_reject_invalid_second_index_array(indices):
    state = Distribution.maxwellian(SimulationConfig().species_a)
    p = state.grid.points[:1]
    batch = CollisionBatch(np.array([0]), indices, p, p)
    with pytest.raises(ValueError, match="CollisionBatch"):
        advance_self(state, batch, 1e-3)


def test_empty_collision_batch_is_a_no_op():
    config = SimulationConfig()
    a = Distribution.maxwellian(config.species_a)
    b = Distribution.maxwellian(config.species_b)
    indices = np.empty(0, dtype=np.int64)
    p = np.empty((0, 3))
    batch = CollisionBatch(indices, indices, p, p)
    assert advance(a, b, batch, 1e-3) == 0
    assert advance_self(a, batch, 1e-3) == 0
