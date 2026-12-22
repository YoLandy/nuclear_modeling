"""The comparison must use the same physical slice and time on both meshes."""

import numpy as np
import pytest

from examples.channel.run import run
from gas_relaxation.grids.channel import build_channel_mesh
from gas_relaxation.postprocessing.sections import (
    possible_stagnation_cells,
    read_series,
    section,
    time_indices,
)


@pytest.mark.parametrize("r", (16, 32))
def test_common_section_interpolates_linear_z_and_reflects_y(r):
    centers = build_channel_mesh(r).centers
    # Vary in z and shuffle to make the test independent of extrusion order.
    centers = centers[np.random.default_rng(2026).permutation(len(centers))]
    x, y, z = centers.T
    velocity = np.column_stack((x + 2 * z, y * (1 + z), np.zeros_like(z)))
    frames = section(centers, np.stack((velocity, velocity * 2)), r)
    xx, yy = np.meshgrid((np.arange(4 * r) + 0.5) / r - 1.5, (np.arange(2 * r) + 0.5) / r - 1)
    fluid = (xx < 0) | (xx > 1) | (np.abs(yy) < 0.5)
    assert frames.shape == (2, 2, 2 * r, 4 * r)
    assert np.isnan(frames[:, :, ~fluid]).all()
    for j, (u, v) in enumerate(frames, start=1):
        np.testing.assert_allclose(u[fluid], j * (xx[fluid] + 2 / 32))
        np.testing.assert_allclose(v[fluid], j * yy[fluid] * (1 + 1 / 32))


def test_series_uses_exact_times_and_leaves_initial_gas_at_rest(tmp_path):
    centers = build_channel_mesh(16).centers
    times = np.arange(11) * 0.05
    velocity = np.broadcast_to(times[:, None, None], (len(times), len(centers), 3)).copy()
    velocity[0] = 1e-17
    np.savez(
        tmp_path / "fields.npz",
        centers=centers,
        times=times,
        velocity=velocity,
        right_density=1e-7,
        resolution=16,
        velocity_order=8,
    )
    frames = read_series(tmp_path, 16, [0, 0.25, 0.5])
    assert np.nanmax(np.abs(frames[0])) == 0.0
    np.testing.assert_array_equal(frames[:, 0, 16, 24], [0.0, 0.25, 0.5])
    with pytest.raises(ValueError, match="No saved frame"):
        read_series(tmp_path, 16, [0.24])


def test_read_series_masks_initial_vacuum_from_channel_run(tmp_path):
    run(tmp_path, nodes=4, resolution=16, interval=0.05, duration=0.05)
    initial, later = read_series(tmp_path, 16, [0, 0.05])
    x, y = np.meshgrid((np.arange(64) + 0.5) / 16 - 1.5, (np.arange(32) + 0.5) / 16 - 1)
    filled = (x < 0) | ((x < 0.5) & (abs(y) < 0.5))
    assert (initial[:, filled] == 0).all()
    assert np.isnan(initial[:, ~filled]).all()
    assert later[0, 16, 32] > 0  # First cell to the right of the initial front.
    assert np.isnan(later[:, :, -1]).all()


def test_mixed_section_requires_gas_in_both_layers(tmp_path):
    centers = build_channel_mesh(32).centers
    x, _, z = centers.T
    velocity = np.ones((3, len(z), 3))
    density = np.ones(velocity.shape[:2])
    density[0] = 0
    density[1, (x > 0.5) & (z == 1 / 64)] = 0
    density[2, (x > 0.5) & (z == 3 / 64)] = 0
    velocity[0] = np.nan
    velocity[1, density[1] == 0] = np.nan
    # Even if a writer used zero for vacuum, the density determines the mask.
    velocity[2, density[2] == 0] = 0
    np.savez(
        tmp_path / "fields.npz",
        centers=centers,
        resolution=32,
        times=[0, 1, 2],
        density=density,
        velocity=velocity,
    )
    fields = read_series(tmp_path, 32, [0, 1, 2])
    assert np.isnan(fields[0]).all()
    assert np.isnan(fields[1:, :, :, 64:]).all()
    assert (fields[1:, :, 32, :64] == 1).all()

    # Vacuum in one layer must not hide a bad value in the occupied layer.
    velocity[1, (x > 0.5) & (z == 3 / 64), 0] = np.nan
    with pytest.raises(ValueError, match="Missing velocity"):
        section(centers, velocity, 32, density=density)


@pytest.mark.parametrize("bad", [-1, np.nan, np.inf])
def test_invalid_density_is_not_vacuum(bad):
    centers = build_channel_mesh(16).centers
    density = np.full((1, len(centers)), bad)
    with pytest.raises(ValueError, match="concentration"):
        section(centers, np.zeros((1, len(centers), 3)), 16, density=density)


def test_backflow_alone_does_not_imply_stagnation():
    x, y = np.meshgrid([-1.0, 1.0], [-1.0, 1.0])
    field = np.stack((-y, x))
    assert possible_stagnation_cells(field) == 1
    assert possible_stagnation_cells(np.stack((-y, x + 2))) == 0
    field[:, 0, 0] = np.nan
    assert possible_stagnation_cells(field) == 0


def test_default_series_keeps_both_ends_and_rejects_missing_frames():
    times = np.linspace(0, 4, 81)
    selected = time_indices(times)
    assert len(selected) == 8
    np.testing.assert_array_equal(selected[[0, -1]], [0, 80])
    np.testing.assert_array_equal(time_indices(times[:3]), [0, 1, 2])
    np.testing.assert_array_equal(time_indices(times, [0.0, 0.15, 4.0]), [0, 3, 80])
    with pytest.raises(ValueError, match="No saved frame"):
        time_indices(times, [4.1])
