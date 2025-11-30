import numpy as np

from .constants import Vcut, Nx, Ny, Nz

from .grid_operations import (
    get_eijk,
    calc_vel_by_ind,
    get_velocity_from_indices,
    get_grid_indices,
    get_nearest,
    make_grid,
    check_nearest_funcs,
    get_center_ind,
    get_dotted,
)

from .filters import (
    filter_velocities_by_rel,
    filter_by_norm_mask,
    filter_3d_velocities_by_magnitude_single_array,
)


def get_random_velocities(N, Vcut=Vcut):
    velocities = np.random.uniform(-Vcut, Vcut, size=(N, 3))
    velocities_1 = np.random.uniform(-Vcut, Vcut, size=(N, 3))
    bs = np.random.uniform(0, 1, size=N)
    eps = np.random.uniform(0, 2 * np.pi, size=N)
    return velocities, velocities_1, bs, eps


def get_dotted_clean_velocities(N, Vcut=Vcut):
    vels, vels1, bs, eps = get_random_velocities(N, Vcut)

    vels, vels1 = get_dotted(vels), get_dotted(vels1)

    mask1 = filter_by_norm_mask(vels, Vcut)
    mask2 = filter_by_norm_mask(vels1, Vcut)
    mask3 = filter_velocities_by_rel(vels, vels1)

    mask = mask1 & mask2 & mask3

    return vels[mask], vels1[mask], bs[mask], eps[mask]


def get_Eijk(eta_centres, vcentres):
    """
    Вычисляет Eijk для вектора скоростей

    Eijk - массив где для n ый элемент - массив энергий точек вокруг центра
    """
    Eijk = []

    for i in range(len(eta_centres)):
        eta_center = eta_centres[i]
        indijk = eta_center + get_eijk()
        vels = calc_vel_by_ind(indijk)
        vcenter = vcentres[i]
        Eijk.append(np.sum((vels - vcenter) ** 2, axis=1))

    Eijk = np.array(Eijk)
    return Eijk


def filter_by_nearest_ind_norm(
    eta_nearests, eta_nearests_1, vels, vels1, velout, velout1
):
    mask1 = filter_by_norm_mask(get_velocity_from_indices(eta_nearests))
    mask2 = filter_by_norm_mask(get_velocity_from_indices(eta_nearests_1))
    mask = mask1 & mask2

    eta_nearests = eta_nearests[mask]
    eta_nearests_1 = eta_nearests_1[mask]
    vels = vels[mask]
    vels1 = vels1[mask]
    velout = velout[mask]
    velout1 = velout1[mask]
    return eta_nearests, eta_nearests_1, vels, vels1, velout, velout1


def calc_mu_lambda_s_r(
    e0,
    enear,
    Eijk_i,
    eta_near,
    eta_near_1,
    eta_center,
    velin_i,
    velin1_i,
    velout_i,
    velout1_i,
    grid,
):
    node1 = get_grid_indices(velin_i)
    node2 = get_grid_indices(velin1_i)

    if e0 == enear:
        return eta_near, eta_near_1, np.array([[0, 0, 0]]), 1

    if e0 < enear:
        indices = np.where(Eijk_i <= e0)[0]

    if e0 > enear:
        indices = np.where(Eijk_i >= e0)[0]

    eijk_masked = get_eijk()[indices]

    if len(eijk_masked) == 0:
        return None, None, None, None

    grid_vels = calc_vel_by_ind(eta_center + eijk_masked)
    grid_vels_filtered = filter_3d_velocities_by_magnitude_single_array(grid_vels, Vcut)

    if len(grid_vels_filtered) == 0:
        return None, None, None, None

    if e0 < enear:
        lambda_i = get_grid_indices(get_nearest(velout_i, grid_vels_filtered))
        s_i = eta_near - lambda_i

    if e0 > enear:
        lambda_i = np.array(eta_near)
        s_i = get_grid_indices(get_nearest(velout_i, grid_vels_filtered)) - lambda_i

    mu_i = node1 + node2 - lambda_i

    if (
        np.linalg.norm(calc_vel_by_ind(mu_i)) > Vcut
        or np.linalg.norm(calc_vel_by_ind(mu_i - s_i)) > Vcut
        or np.linalg.norm(calc_vel_by_ind(lambda_i + s_i)) > Vcut
        or np.linalg.norm(calc_vel_by_ind(lambda_i)) > Vcut
    ):
        return None, None, None, None

    vmu, vlambd = get_velocity_from_indices(mu_i), get_velocity_from_indices(lambda_i)
    vmus, vlambds = get_velocity_from_indices(mu_i - s_i), get_velocity_from_indices(
        lambda_i + s_i
    )

    e0 = np.sum(velin_i**2 + velin1_i**2)
    e1 = np.sum(vmu**2 + vlambd**2)
    e2 = np.sum(vmus**2 + vlambds**2)

    if (s_i == 0).all():
        r_i = 1
    else:
        if e2 == e1:
            return None, None, None, None

        r_i = (e0 - e1) / (e2 - e1)

    return mu_i, lambda_i, s_i, r_i


def get_interpolation_indicies_and_r(vels, vels1, velout, velout1, grid=make_grid()):
    lambda_ = []
    mu = []
    s = []
    r = []
    get_rid_indicies = []

    eta_nearests = get_grid_indices(velout)
    eta_nearests_1 = get_grid_indices(velout1)

    eta_nearests, eta_nearests_1, vels, vels1, velout, velout1 = (
        filter_by_nearest_ind_norm(
            eta_nearests, eta_nearests_1, vels, vels1, velout, velout1
        )
    )

    check_nearest_funcs(grid, eta_nearests, eta_nearests_1, vels, vels1)

    eta_centers = get_center_ind(velout)

    E0 = np.sum((vels1 - vels) ** 2, axis=1) * 0.25

    vcentres = (vels + vels1) / 2
    Eijk = get_Eijk(eta_centers, vcentres)

    e = eta_nearests - eta_centers

    indices = np.argmax((e[:, None, :] == get_eijk()).all(axis=2), axis=1)
    Enear = Eijk[np.arange(len(Eijk)), indices]

    for i in range(len(Eijk)):
        e0 = E0[i]
        enear = Enear[i]
        eta_center = eta_centers[i]
        eta_near = eta_nearests[i]

        mu_i, lambda_i, s_i, r_i = calc_mu_lambda_s_r(
            e0,
            enear,
            Eijk[i],
            eta_near.reshape(1, -1),
            eta_nearests_1[i].reshape(1, -1),
            eta_center.reshape(1, -1),
            vels[i].reshape(1, -1),
            vels1[i].reshape(1, -1),
            velout[i].reshape(1, -1),
            velout1[i].reshape(1, -1),
            grid,
        )

        if mu_i is None:
            get_rid_indicies.append(i)
            continue

        r.append(r_i)
        lambda_.append(lambda_i)
        mu.append(mu_i)
        s.append(s_i)

    mask = np.ones(len(vels), dtype=bool)
    mask[get_rid_indicies] = False

    vels = vels[mask]
    vels1 = vels1[mask]
    velout = velout[mask]
    velout1 = velout1[mask]

    r = np.array(r)
    lambda_ = np.array(lambda_)
    mu = np.array(mu)
    s = np.array(s)

    return (
        mu.reshape(-1, 3),
        lambda_.reshape(-1, 3),
        s.reshape(-1, 3),
        r,
        vels,
        vels1,
        velout,
        velout1,
    )


def check_interpolation(mus, lambdas, s, r, vels, vels1):
    for i in range(len(mus)):
        mu_i = mus[i : i + 1]
        lambda_i = lambdas[i : i + 1]
        s_i = s[i : i + 1]

        v, v1 = vels[i : i + 1], vels1[i : i + 1]

        vmu, vlambd = get_velocity_from_indices(mu_i), get_velocity_from_indices(
            lambda_i
        )

        vmus, vlambds = get_velocity_from_indices(
            mu_i - s_i
        ), get_velocity_from_indices(lambda_i + s_i)

        assert np.linalg.norm(vlambd + vmu - vlambds - vmus) < 1e-13
        assert np.linalg.norm(vlambds + vmus - v - v1) < 1e-13
        assert -1e-13 < r[i] and r[i] < 1 + 1e-13
