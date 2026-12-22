import numpy as np
import pytest
from numba import njit

from gas_relaxation.solvers.reference import (
    AREA,
    LENGTH,
    _bounce,
    _fold,
    _next_face,
    _passage,
    reference,
    trapped_fraction,
    well_mixed,
)


def test_analytic_slow_fraction_and_long_time_limit():
    assert trapped_fraction(0) == 1.0
    assert trapped_fraction(270) == pytest.approx(0.002216340302, abs=1e-12)
    assert trapped_fraction(1e7) * 1e7 == pytest.approx(1.5 / np.sqrt(2 * np.pi))
    with pytest.raises(ValueError):
        trapped_fraction(-1)


def test_mixing_timescale_for_open_aperture():
    tau = LENGTH * np.sqrt(2 * np.pi) / AREA
    np.testing.assert_allclose(well_mixed([0, tau], 1), [0, 1 - np.exp(-1)])
    with pytest.raises(ValueError):
        well_mixed([0], 1.01)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -0.01])
def test_mixing_rejects_invalid_times(bad):
    with pytest.raises(ValueError, match="times"):
        well_mixed([0, bad], 1)


@pytest.mark.parametrize("params", [{"size": 1.5}, {"batches": 0}, {"seed": 2**32 - 1}])
def test_invalid_sampling_parameters(params):
    with pytest.raises(ValueError):
        reference([0, 1], **params)


def test_specular_planes_and_diagonal():
    np.testing.assert_allclose(_fold(0.25, -1, 5.5), (0.75, -1))
    np.testing.assert_allclose(_fold(0.5, 1.5, 2), (0.5, -1.5))
    dt, face = _next_face(0.5, 0.25, 0.25, 0.25, 1.0, 1.0)
    assert face == 6
    assert dt == pytest.approx(3 / 32)
    assert _bounce(2, -1.0, -2.0, 3.0) == (-1.0, 2.0, 3.0)
    assert _bounce(3, -1.0, 2.0, -3.0) == (-1.0, 2.0, 3.0)


def test_midplane_crossings_are_signed():
    times = np.array([0.0, 0.25, 0.75, 1.0, 2.0])
    counts = np.zeros(len(times), dtype=np.int64)
    face, *_ = _passage(1.0, 0.1, 0.1, -1.0, 0.0, 0.0, 0.0, times, counts)
    assert face == 0
    np.testing.assert_array_equal(counts.cumsum(), [0, 0, 1, 1, 1])
    face, *_ = _passage(0.0, 0.1, 0.1, 1.0, 0.0, 0.0, 1.0, times, counts)
    assert face == 1
    np.testing.assert_array_equal(counts.cumsum(), [0, 0, 1, 1, 0])


@njit
def diffuse_sample(count):
    np.random.seed(10)
    sample = np.empty((count, 3))
    for i in range(count):
        x, y, z = _bounce(6, 0.0, 0.0, 0.0)
        sample[i] = x, (y - z) / np.sqrt(2), -(y + z) / np.sqrt(2)
    return sample


def test_diagonal_diffusion_uses_flux_weighted_normal():
    sample = diffuse_sample(100_000)
    assert np.all(sample[:, 2] > 0)
    np.testing.assert_allclose(sample.mean(axis=0), [0, 0, np.sqrt(np.pi / 2)], atol=0.02)
    np.testing.assert_allclose((sample**2).mean(axis=0), [1, 1, 2], atol=0.03)


def test_sampled_uninterrupted_flights_match_analytic_bound():
    t = np.array([0.0, 0.5, 1.0, 4.0, 100.0, 270.0])
    n, trapped, k = reference(t, batches=16, size=5000, seed=194)
    N = n.shape[0] * 5000
    p = np.array([trapped_fraction(time) for time in t])
    assert np.all(np.abs(trapped.sum(axis=0) / N - p) <= 6 * np.sqrt(p * (1 - p) / N) + 1 / N)
    assert np.all(n[:, 0] == 0)
    assert np.all(n + trapped <= 5000)
    assert 0.49 < k.sum() / N < 0.54
    assert 0.08 < n[:, 3].sum() / N < 0.11
