import numpy as np

from gas_relaxation.collisions import elastic_momenta
from gas_relaxation.collisions.cross import apply_transfers
from gas_relaxation.collisions.projection import project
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
