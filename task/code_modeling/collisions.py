import numpy as np

from .filters import filter_by_norm_mask


def get_g_new(g, theta, eps):
    """
    Функция, которая возвращает новые относительные скорости после соударения
    """
    gx, gy, gz = g
    gxy = np.sqrt(gx**2 + gy**2)
    gabs = np.sqrt(np.sum(g**2))

    if gxy == 0 or gabs / gxy > 100:
        gxnew = gabs * np.sin(eps) * np.sin(theta)
        gynew = gabs * np.cos(eps) * np.sin(theta)
        gznew = gabs * np.cos(theta)
    else:
        g_new = g * np.cos(theta)
        gxnew, gynew, gznew = g_new
        gxnew = (
            gxnew
            - (gx * gz / gxy) * np.cos(eps) * np.sin(theta)
            + (gabs * gy / gxy) * np.sin(eps) * np.sin(theta)
        )
        gynew = (
            gynew
            - (gy * gz / gxy) * np.cos(eps) * np.sin(theta)
            - (gabs * gx / gxy) * np.sin(eps) * np.sin(theta)
        )
        gznew = gznew + gxy * np.cos(eps) * np.sin(theta)

    return np.array([gxnew, gynew, gznew])


def get_new_velocities(vel, vel1, theta, eps, checks=False):
    gs = vel1 - vel
    gs_new = np.array([get_g_new(gs[i], theta[i], eps[i]) for i in range(len(gs))])

    vel_out = (vel + vel1) / 2 - gs_new / 2
    vel_1_out = (vel + vel1) / 2 + gs_new / 2

    if checks:
        check_gs_modules(gs, gs_new)
        check_laws(vel, vel1, vel_out, vel_1_out)

    mask1 = filter_by_norm_mask(vel_out)
    mask2 = filter_by_norm_mask(vel_1_out)
    mask = mask1 & mask2

    vel_out = vel_out[mask]
    vel_1_out = vel_1_out[mask]

    velocities_in = vel[mask]
    velocities_1_in = vel1[mask]

    return velocities_in, velocities_1_in, vel_out, vel_1_out


def check_gs_modules(gs, gs_new):

    for i in range(len(gs_new)):
        assert np.linalg.norm(gs_new[i]) - np.linalg.norm(gs[i]) < 1e-13


def check_laws(vel_in, vel_1_in, vel_out, vel_1_out):
    for i in range(len(vel_in)):
        v, v1 = vel_in[i], vel_1_in[i]
        vnew, v1new = vel_out[i], vel_1_out[i]

        assert (v**2).sum() + (v1**2).sum() - (vnew**2).sum() - (v1new**2).sum() < 1e-13
        assert np.linalg.norm(v + v1 - vnew - v1new) < 1e-13
