import numpy as np
import pytest

from gas_relaxation.postprocessing.streamlines import (
    clear_segment,
    evaluate,
    half_line,
    inside,
    long_fields,
    raster,
    snapshot,
    valid_trace,
)


def test_projection_conserves_momentum_in_split_prism():
    centers = np.array([[1.01, 0.02, 0.02], [1.02, 0.04, 0.04]])
    n = np.array([1.0, 3.0])
    vel = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    a = raster(centers, np.full(2, 0.5), n, vel, 16)
    np.testing.assert_allclose(a[40, 0, 0], [0.25, 0.75, 0.0])


def test_streamline_is_tangent_and_stops_at_membrane():
    a = np.zeros((64, 16, 16, 3))
    a[..., 0] = -2.0
    start = np.array([2.0, 0.75, 0.75])
    line = half_line(a, start, 1 / 128)
    assert 1.0 <= line[-1, 0] < 1.000002
    dx = np.diff(line[:, 0])
    assert np.all((-1 / 128 <= dx) & (dx < 0))
    np.testing.assert_allclose(dx[:100], -1 / 128)
    assert line[-1, 4] < 1e-4
    np.testing.assert_allclose(line[:, 1:3], 0.75)
    a[:] = 0
    assert not len(half_line(a, start, 1 / 128))


def test_normal_velocity_vanishes_only_on_solid_faces():
    for r in (16, 32):
        field = np.full((4 * r, r, r, 3), [2.0, 3.0, -1.0])
        h = 0.5 / r
        for x, inward in ((0.0, -1.0), (1.0, 1.0), (2.5, -1.0)):
            for fraction in (0.0, 0.5, 1.0):
                p = np.array([x + inward * h * fraction, 0.75, 0.6])
                np.testing.assert_allclose(evaluate(field, p), [2 * fraction, 3.0, -1.0])
            np.testing.assert_allclose(evaluate(field, np.array([x, 1.0, 1.0])), 0.0)
        for x in (-1.5, 0.0, 1.0):
            np.testing.assert_allclose(evaluate(field, np.array([x, 0.2, 0.2])), [2.0, 3.0, -1.0])
        np.testing.assert_allclose(evaluate(field, np.array([2.5, 0.2, 0.2])), [0.0, 3.0, -1.0])


def test_channel_walls_and_octagon_vertices_preserve_slip():
    field = np.full((64, 16, 16, 3), [2.0, 3.0, -1.0])
    for y, z, expected in (
        (0.5, 0.1, [2.0, 0.0, -1.0]),
        (0.1, 0.5, [2.0, 3.0, 0.0]),
        (11 / 32, 11 / 32, [2.0, 2.0, -2.0]),
        (0.5, 3 / 16, [2.0, 0.0, 0.0]),
        (3 / 16, 0.5, [2.0, 0.0, 0.0]),
    ):
        np.testing.assert_allclose(evaluate(field, np.array([0.5, y, z])), expected)
        for x in (0.0, 1.0):
            np.testing.assert_allclose(evaluate(field, np.array([x, y, z])), [0.0, *expected[1:]])
    for y in np.linspace(3 / 16, 0.5, 101):
        v = evaluate(field, np.array([0.5, y, 11 / 16 - y]))
        np.testing.assert_allclose(v[1] + v[2], 0.0, atol=1e-14)


def test_approaching_fg_follows_wall_and_slows_at_corner():
    grid = np.full((64, 16, 16, 3), [1.0, 0.4, 0.4])
    start = np.array([2.44, 0.8, 0.8])
    for step in (1 / 128, 1 / 256):
        line = half_line(grid, start, step)
        assert np.all(line[:, :3] <= [2.5, 1.0, 1.0])
        assert np.all(line[:, :3] >= start - 1e-12)
        assert line[-1, 4] < 1e-4
        np.testing.assert_allclose(line[-1, :3], [2.5, 1.0, 1.0], atol=3e-6)
        # At the last cell centre the line has yet to travel along FG.
        assert line[line[:, 0] > 2.5 - 0.5 / 16, 1].min() < 0.85


def test_zero_velocity_at_interior_stagnation_stops_tracing():
    grid = np.zeros((64, 16, 16, 3))
    grid[..., 0] = (1.821 - ((np.arange(64) + 0.5) / 16 - 1.5))[:, None, None]
    line = half_line(grid, np.array([1.5, 0.7, 0.7]), 1 / 128)
    assert len(line) < 100
    assert np.all(np.diff(line[:, 0]) > 0)
    np.testing.assert_allclose(line[-1, 0], 1.821, atol=1e-6)


def test_no_shortcut_through_octagon_corner():
    a = np.array([0.98, 0.34, 0.34])
    b = np.array([1.02, 0.36, 0.36])
    assert inside(a) and inside(b)
    assert not clear_segment(a, b)
    assert clear_segment(a, np.array([1.02, 0.34, 0.34]))
    touch = np.array([1.0, 0.36, 0.36])
    assert clear_segment(b, touch) and clear_segment(touch, b)
    assert not clear_segment(a, touch)


def test_rounded_point_cannot_close_off_a_grazing_passage():
    line = np.array([[-4e-8, 0.3400001, 0.3475], [1e-7, 0.3399990, 0.3475]])
    assert valid_trace(line)
    assert not valid_trace(np.round(line, 7))


def test_symmetry_and_linear_field_interpolation():
    x, y, z = np.indices((64, 16, 16))
    field = np.stack([(x + 0.5) / 16 - 1.5, (y + 0.5) / 16, (z + 0.5) / 16], axis=-1)
    for point in ([1.37, 0.784, 0.823], [0.55, 0.057, 0.0], [-0.3, 0.0, 0.2]):
        np.testing.assert_allclose(evaluate(field, np.array(point)), point, atol=1e-14)


def test_long_series_retains_every_frame_and_checks_overlap():
    def archive(times):
        return {
            "times": times,
            "centers": np.ones((1, 3)),
            "volumes": np.ones(1),
            "zones": np.array([13]),
            "resolution": np.array(16),
            "right_density": np.array(1e-7),
            "nodes": np.array(16),
            "cutoff": np.array(5.0),
            "density": times[:, None] / 270,
            "velocity": np.tile(times[:, None, None], (1, 1, 3)),
        }

    early = archive(np.arange(201) * 0.05)
    late = archive(np.r_[np.arange(6), np.arange(10, 271, 5)])
    times, density, speed = long_fields(early, late)
    assert len(times) == 253
    np.testing.assert_array_equal(times[[0, 199, 200, 201, -1]], [0, 9.95, 10, 15, 270])
    np.testing.assert_allclose(density[:, 0], times / 270)
    np.testing.assert_allclose(speed[:, 0, 1], times)
    late["velocity"][6, 0, 1] += 1
    with np.testing.assert_raises(AssertionError):
        long_fields(early, late)


def test_long_viewer_uses_volume_weights_and_correct_corner():
    centers = np.array([[-0.1, 0.3, 0.3], [1.03, 0.97, 0.97], [2.2, 0.2, 0.3]])
    u = np.array([[0.02, 0, 0], [-3.11e-7, 0, 0], [0, 0.003, 0.004]])
    f = snapshot(centers, np.array([1.0, 2.0, 1.0]), np.array([1.0, 0.85, 1.0]), u, 16, 270)
    assert f["peak"] == 0.02 and f["corner"] == -3.11e-7 and f["corner_n"] == 0.85
    np.testing.assert_allclose([f["mean"], f["fraction"]], [0.9, 2 / 3])


def test_line_speed_uses_all_components_before_normalization():
    grid = np.full((64, 16, 16, 3), [-3.0, 4.0, 12.0])
    line = half_line(grid, np.array([2.0, 0.4, 0.4]), 1 / 128)
    np.testing.assert_allclose(line[:10, 3], -3.0)
    np.testing.assert_allclose(line[:10, 4], 13.0)


def test_turn_keeps_transverse_speed_when_axial_flow_reverses(monkeypatch):
    from gas_relaxation.postprocessing import streamlines as streams

    monkeypatch.setattr(streams, "SEEDS", ((1.8, 0.695, 0.61),))
    grid = np.zeros((64, 16, 16, 3))
    grid[..., 0] = ((np.arange(16) + 0.5) / 16 - 0.7)[None, :, None]
    grid[..., 1] = 0.5
    line = np.asarray(streams.paths(grid)[0])
    turn = line[line[:, 3] == 0]
    assert len(turn) == 1
    np.testing.assert_allclose(turn[0, [1, 4]], [0.7, 0.5], atol=2e-5)


def test_cloud_only_includes_reverse_cells_on_right_with_local_speed():
    centers = np.array([[-0.25, 0.5, 0.5], [1.25, 0.5, 0.5], [1.5, 0.5, 0.5], [2.0, 0.5, 0.5]])
    velocity = np.array([[-1.0, 0, 0], [-3e-7, 4e-7, 0], [0, 1.0, 0], [0.1, 0, 0]])
    f = snapshot(centers, np.ones(4), np.ones(4), velocity, 16, 270)
    np.testing.assert_allclose(f["cloud"], [[1.25, 0.5, 0.5, 5e-7]])


def test_vacuum_does_not_contaminate_occupied_half_of_split_prism():
    centers = np.array([[1.01, 0.02, 0.02], [1.02, 0.04, 0.04]])
    velocity = np.array([[1.0, 2.0, 3.0], [np.nan, np.nan, np.nan]])
    density = np.array([1.0, 0.0])
    volumes = np.full(2, 0.5)
    grid = raster(centers, volumes, density, velocity, 16)
    np.testing.assert_allclose(grid[40, 0, 0], velocity[0])
    frame = snapshot(centers, volumes, density, velocity, 16, 0.0)
    assert frame["peak"] == np.linalg.norm(velocity[0])
    assert frame["minimum"] == 1.0
    assert frame["corner"] is None
    assert frame["mean"] == 0.5


def test_empty_right_reservoir_keeps_global_speed():
    centers = np.array([[-0.25, 0.5, 0.5], [1.03, 0.97, 0.97]])
    velocity = np.array([[0.25, 0, 0], [np.nan, np.nan, np.nan]])
    frame = snapshot(centers, np.ones(2), np.array([1.0, 0.0]), velocity, 16, 0.0)
    assert frame["peak"] == 0.25
    assert frame["mean"] == frame["corner_n"] == 0.0
    assert frame["corner"] is frame["minimum"] is frame["fraction"] is None
    assert frame["cloud"] == []


def _archive(tmp_path, name, times, resolution=16, *, grid=None):
    path = tmp_path / name
    np.savez(
        path,
        times=np.asarray(times),
        centers=np.array([[1.25, 0.5, 0.5]]),
        volumes=np.ones(1),
        zones=np.array([13]),
        resolution=resolution,
        right_density=0.0,
        **(grid if grid is not None else {"nodes": 12, "cutoff": 5.0}),
        density=np.array(times)[:, None],
        velocity=np.zeros((len(times), 1, 3)),
    )
    return str(path)


def _viewer_data(path):
    import json

    html = path.read_text(encoding="utf-8")
    assert "__DATA__" not in html
    return json.JSONDecoder().raw_decode(
        html.split("const series", 1)[1].split("=", 1)[1].lstrip()
    )[0]


def test_viewer_distinguishes_vacuum_from_stationary_gas(tmp_path):
    from examples.channel.streamlines import main

    main([_archive(tmp_path, "stationary.npz", [0.0, 1.0])])
    vacuum, gas = _viewer_data(tmp_path / "flow.html")["16"]["frames"]
    for key in ("corner", "minimum", "peak", "fraction"):
        assert vacuum[key] is None
        assert gas[key] == 0.0
    assert vacuum["lines"] == []


def test_viewer_supports_one_frame_and_independent_grid_timelines(tmp_path):
    from examples.channel.streamlines import main

    first = _archive(tmp_path, "first.npz", [0.425], grid={"velocity_order": 6})
    main([first])
    assert _viewer_data(tmp_path / "flow.html")["16"]["frames"][0]["t"] == 0.425

    second = _archive(tmp_path, "second.npz", [0.0, 0.125, 3.75], resolution=32)
    output = tmp_path / "viewer" / "comparison.html"
    main([first, second, "--output", str(output)])
    data = _viewer_data(output)
    assert data["16"]["nodes"] == 12
    assert data["32"]["nodes"] == 12
    assert len(data["16"]["frames"]) == 1
    assert [f["t"] for f in data["32"]["frames"]] == [0.0, 0.125, 3.75]


def test_viewer_combines_interleaved_times_with_an_overlap(tmp_path):
    from examples.channel.streamlines import main

    first = _archive(tmp_path, "first.npz", [0.0, 0.3, 4.5])
    second = _archive(tmp_path, "second.npz", [0.1 + 0.2, 2.0, 8.0])
    main([first, second])
    data = _viewer_data(tmp_path / "flow.html")
    assert [f["t"] for f in data["16"]["frames"]] == [0.0, 0.3, 2.0, 4.5, 8.0]


@pytest.mark.parametrize(
    "grid",
    [{"nodes": 16, "cutoff": 5.0}, {"nodes": 12, "cutoff": 4.0}, {"velocity_order": 6}],
)
def test_viewer_cannot_splice_incompatible_momentum_grids(tmp_path, grid):
    from examples.channel.streamlines import main

    first = _archive(tmp_path, "first.npz", [0.0])
    second = _archive(tmp_path, "second.npz", [1.0], grid=grid)
    with pytest.raises(ValueError, match="momentum grids"):
        main([first, second])
