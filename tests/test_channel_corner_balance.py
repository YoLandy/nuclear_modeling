import numpy as np

from gas_relaxation.postprocessing.balance import sample, setup


def test_corner_equilibrium_has_two_equal_currents_on_each_face():
    solver, state, cells, faces = setup(nodes=6)
    state.g.fill(1.0)
    state.scratch.fill(1.0)
    before, after, current = sample(solver, state, cells, faces)
    one_way = solver.weights @ np.maximum(solver.grid.points[:, 0], 0.0)
    np.testing.assert_allclose(current, one_way, rtol=0, atol=1e-14)
    np.testing.assert_allclose(before, after, rtol=0, atol=1e-14)


def test_all_six_corner_faces_against_independent_full_mesh_step():
    solver, state, cells, faces = setup(nodes=6)
    mesh = solver.mesh
    rng = np.random.default_rng(105)
    state.g[:] = rng.random(state.g.shape)
    # Values on the diagonal must be invariant under exchange of y and z.
    _, y, z = mesh.centers[state.keep].T
    diagonal = state.g[y == z]
    state.g[y == z] = (diagonal + diagonal[:, state.perm]) / 2
    full = state.expand()
    before, after, current = sample(solver, state, cells, faces)
    for i, cell in enumerate(cells):
        for j, face in enumerate(faces[i]):
            axis, positive = divmod(j, 2)
            sign = 2 * positive - 1
            normal_speed = sign * solver.grid.points[:, axis]
            expected_out = solver.weights @ (np.maximum(normal_speed, 0.0) * full[cell])
            if face.tag:
                expected_in = expected_out
            else:
                pos = mesh.centers[cell].copy()
                pos[axis] += sign / mesh.resolution
                other = np.flatnonzero(np.all(mesh.centers == pos, axis=1)).item()
                expected_in = solver.weights @ (np.maximum(-normal_speed, 0.0) * full[other])
            np.testing.assert_allclose(
                current[i, j], [expected_in, expected_out], atol=1e-14, rtol=0
            )
    steps, _ = solver.advance(full, state.dt)
    assert steps == 1
    expected = full[cells] @ solver.weights
    np.testing.assert_allclose(after, expected, rtol=0, atol=1e-14)
    dn = state.dt * mesh.resolution * (current[..., 0] - current[..., 1]).sum(axis=1)
    np.testing.assert_allclose(expected - before, dn, rtol=0, atol=1e-14)


def test_corner_example_records_each_step_without_precomputed_archives(tmp_path):
    from examples.channel.balance import run

    run(tmp_path, nodes=4, cutoff=4.0, duration=0.05)
    with np.load(tmp_path / "balance.npz") as data:
        assert data["nodes"] == 4 and data["cutoff"] == 4.0
        np.testing.assert_allclose(data["times"][[0, -1]], [0.0, 0.05])
        np.testing.assert_array_equal(data["corners"], ["DE", "FG"])
        np.testing.assert_allclose(data["residual"], 0, atol=1e-14)
        np.testing.assert_array_equal(data["before"][1:], data["after"][:-1])
