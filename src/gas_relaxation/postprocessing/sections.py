"""Extract physical sections from cell-centred fields of the quarter-domain mesh."""

from pathlib import Path

import numpy as np


def time_indices(available, times=None):
    """Select saved times only. By default take up to eight frames including both ends."""
    available = np.asarray(available)
    if (
        available.ndim != 1
        or not available.size
        or not np.isfinite(available).all()
        or np.any(np.diff(available) <= 0)
    ):
        raise ValueError("Saved times must be finite and strictly increasing.")
    if times is None:
        return np.linspace(0, len(available) - 1, min(8, len(available))).round().astype(int)
    times = np.asarray(times)
    if times.ndim != 1 or not times.size or not np.isfinite(times).all():
        raise ValueError("Expected a nonempty sequence of finite times.")
    right = np.searchsorted(available, times).clip(0, len(available) - 1)
    left = np.maximum(right - 1, 0)
    closer = np.abs(available[left] - times) < np.abs(available[right] - times)
    index = np.where(closer, left, right)
    missing = ~np.isclose(available[index], times, rtol=0, atol=1e-11)
    if missing.any():
        raise ValueError(f"No saved frame at t={times[missing][0]:g}.")
    return index


def _layer(centers, resolution, k):
    """Map the regular part of one z layer to (y, x), independent of file ordering."""
    r = resolution
    if r <= 0 or r % 16:
        raise ValueError("Expected a positive multiple of 16 cells across the channel.")
    x, y, z = centers.T
    ids = np.flatnonzero(np.isclose(z, (k + 0.5) / r, rtol=0, atol=1e-12))
    ids = ids[np.lexsort((x[ids], y[ids]))]
    # The channel occupies half the reservoir height on the central layers.
    j, i = np.indices((r, 4 * r))
    fluid = (i < 3 * r // 2) | (i >= 5 * r // 2) | (j < r // 2)
    j, i = j[fluid], i[fluid]
    if (
        len(ids) != len(i)
        or not np.allclose(x[ids], (i + 0.5) / r - 1.5, rtol=0, atol=1e-12)
        or not np.allclose(y[ids], (j + 0.5) / r, rtol=0, atol=1e-12)
    ):
        raise ValueError("Missing or misaligned cells in the longitudinal section.")
    return ids, j, i


def _reflect_y(values, j, i, resolution):
    """Reflect the last component (u_y) with a sign change. The solid stays masked."""
    r = resolution
    result = np.full((*values.shape[:2], 2 * r, 4 * r), np.nan)
    result[:, :, r + j, i] = values
    result[:, :, r - 1 - j, i] = values
    result[:, -1, :r] *= -1
    return result


def longitudinal(data, *, threshold=0.0):
    """Return n, T, |u|, u_x and u_y in the first layer above z=0.

    Arrays have axes (time, field, y, x). In vacuum only density is defined.
    A positive optional threshold masks the other moments in dilute cells too.
    """
    r = int(data["resolution"])
    ids, j, i = _layer(data["centers"], r, 0)
    n = data["density"][:, ids]
    u = data["velocity"][:, ids]
    temperature = data["temperature"][:, ids]
    if not np.isfinite(n).all() or np.any(n < 0):
        raise ValueError("Invalid concentration in the longitudinal section.")
    speed = np.linalg.norm(u, axis=-1)
    values = np.stack((n, temperature, speed, u[..., 0], u[..., 1]), axis=1)
    defined = (n > 0) & (n >= threshold)
    values[:, 1:] = np.where(defined[:, None], values[:, 1:], np.nan)
    if not np.isfinite(values[:, 1:]).all(axis=1)[defined].all():
        raise ValueError("Missing temperature or velocity in a gas cell.")
    return _reflect_y(values, j, i, r)


def section(centers, velocity, resolution, *, density=None):
    """Velocity components (u_x, u_y) at z/W=1/32 for comparisons across meshes.

    On W/16 the plane passes through cell centres. On W/32 it lies midway
    between the first two layers. Interpolation requires gas on both sides.
    Without density all sampled cells are assumed filled. The returned axes
    are (time, component, y, x), with NaN in solids and vacuum.
    """
    if density is not None and density.shape != velocity.shape[:2]:
        raise ValueError("Concentration and velocity must cover the same cells and times.")

    def layer_velocity(ids):
        u = velocity[:, ids]
        if density is None:
            filled = np.ones(u.shape[:2], dtype=bool)
        else:
            n = density[:, ids]
            if not np.isfinite(n).all() or np.any(n < 0):
                raise ValueError("Invalid concentration in the longitudinal section.")
            filled = n > 0
        if not np.isfinite(u[filled]).all():
            raise ValueError("Missing velocity in a gas cell.")
        return np.where(filled[..., None], u[..., :2], np.nan)

    ratio = resolution // 16
    lower, upper = (ratio - 1) // 2, ratio // 2
    ids, j, i = _layer(centers, resolution, lower)
    values = layer_velocity(ids)
    if lower != upper:
        other, _, _ = _layer(centers, resolution, upper)
        values = 0.5 * (values + layer_velocity(other))
    return _reflect_y(values.transpose(0, 2, 1), j, i, resolution)


def read_series(folder, resolution, times):
    """Read specified saved velocity frames at a common physical z/W=1/32."""
    with np.load(Path(folder) / "fields.npz", allow_pickle=False) as data:
        if data["resolution"] != resolution:
            raise ValueError("The saved mesh resolution does not match the requested one.")
        index = time_indices(data["times"], times)
        density = data["density"][index] if "density" in data else None
        fields = section(data["centers"], data["velocity"][index], resolution, density=density)
        # Remove floating-point noise only from an initially stationary field.
        for k in np.flatnonzero(data["times"][index] == 0):
            defined = np.isfinite(fields[k])
            if np.max(np.abs(fields[k][defined]), initial=0.0) < 1e-12:
                fields[k][defined] = 0.0
    return fields


def diagonal_velocity(centers, velocity):
    """Sample the downstream symmetry plane y=z, preserving both diagonal prisms."""
    x, y, z = centers.T
    ids = np.flatnonzero((x > 1) & np.isclose(y, z, rtol=0, atol=1e-12))
    axial = np.unique(x[ids])
    radial = np.sqrt(2.0) * np.unique(y[ids])
    if not len(ids) or len(ids) != len(axial) * len(radial):
        raise ValueError("The diagonal section is incomplete.")
    idx = ids[np.lexsort((x[ids], y[ids]))].reshape(len(radial), len(axial))
    if not (np.allclose(x[idx], axial) and np.allclose(np.sqrt(2.0) * y[idx], radial[:, None])):
        raise ValueError("Misaligned cell centres in the diagonal section.")
    ux, uy, uz = np.moveaxis(velocity[idx], -1, 0)
    if not np.allclose(uy, uz, atol=1e-12, rtol=0, equal_nan=True):
        raise ValueError("Velocity is not symmetric across y=z.")
    return axial, radial, ux, (uy + uz) / np.sqrt(2.0)


def possible_stagnation_cells(frame):
    """Necessary condition for a zero of a bilinear vector field in a fluid rectangle.

    Each component must bracket zero between the four corners. A positive count
    alone does not identify a zero, a vortex or a closed streamline.
    """
    corners = np.stack((frame[:, :-1, :-1], frame[:, 1:, :-1], frame[:, 1:, 1:], frame[:, :-1, 1:]))
    valid = np.isfinite(corners).all(axis=(0, 1))
    bracket = (corners.min(axis=0) <= 0) & (corners.max(axis=0) >= 0)
    return np.count_nonzero(valid & bracket.all(axis=0))


def add_background(n, u, temperature, eps, *, equilibrium_temperature=1.0):
    """Mix in the resting bath using its temperature on the chosen grid.

    The inlet is unchanged because the coefficients sum to one. Transport,
    reflection and wall flux normalization in this particular problem are
    linear in f. Mixing *central* temperatures also needs the drift energy.
    """
    if not 0 < eps <= 1:
        raise ValueError("Expected a positive background fraction up to one.")
    if np.any(n < 0) or not np.isfinite(n).all():
        raise ValueError("Invalid concentration in the reference run.")
    velocity = np.where((n > 0)[..., None], u, 0.0)
    thermal = np.where(n > 0, temperature, 0.0)
    density = eps + (1 - eps) * n
    a = (1 - eps) * n / density
    b = eps / density
    drift = np.sum(velocity**2, axis=-1) / 3
    return (
        density,
        a[..., None] * velocity,
        a * thermal + b * equilibrium_temperature + a * b * drift,
    )
