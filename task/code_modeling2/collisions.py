from typing import Tuple

import numpy as np
from code_modeling2.constants import Pcut
from code_modeling2.models import Collisions
from numba import njit


def compute_collisions(
    collisions: Collisions, pcut1=Pcut, pcut2=Pcut
) -> Tuple[Collisions, np.ndarray, np.ndarray, np.ndarray]:
    """returns output velocities from collisions

    Args:
        collisions (Collisions): Collisions object
        pcut (_type_, optional): maximum momenta. Defaults to Pcut.

    Returns:
        Tuple[Collisions, np.ndarray,np.ndarray, np.ndarray]: filtered collisions, offgrid moments a, offgrid moments b, mask
    """
    vel = collisions.dots_a.velocity_indexes.velocity_values
    vel1 = collisions.dots_b.velocity_indexes.velocity_values

    theta = collisions.thetas
    eps = collisions.eps

    m1 = collisions.dots_a.mass
    m2 = collisions.dots_b.mass

    vin, v1in, vout, v1out, mask = compute_collisions_numba(
        vel, vel1, theta, eps, m1, m2, pcut1 * pcut1, pcut2 * pcut2
    )

    vin, v1in, vout, v1out = vin[mask], v1in[mask], vout[mask], v1out[mask]

    assert (
        (
            m1 * (vin**2).sum(axis=1)
            + m2 * (v1in**2).sum(axis=1)
            - m1 * (vout**2).sum(axis=1)
            - m2 * (v1out**2).sum(axis=1)
        )
        < 1e-13
    ).all()

    assert (m1 * (vin) + m2 * (v1in) - m1 * (vout) - m2 * (v1out) < 1e-13).all()

    pout = vout * m1
    pout1 = v1out * m2

    filtered_collisions = collisions.apply_mask(mask)

    return filtered_collisions, pout, pout1, mask


@njit
def get_g_new_numba(gx, gy, gz, theta, eps):
    gxy = np.sqrt(gx * gx + gy * gy)
    gabs = np.sqrt(gx * gx + gy * gy + gz * gz)

    if gxy == 0.0 or gabs / gxy > 100.0:
        gxnew = gabs * np.sin(eps) * np.sin(theta)
        gynew = gabs * np.cos(eps) * np.sin(theta)
        gznew = gabs * np.cos(theta)
    else:
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        cos_e = np.cos(eps)
        sin_e = np.sin(eps)

        gxnew = (
            gx * cos_t
            - (gx * gz / gxy) * cos_e * sin_t
            + (gabs * gy / gxy) * sin_e * sin_t
        )

        gynew = (
            gy * cos_t
            - (gy * gz / gxy) * cos_e * sin_t
            - (gabs * gx / gxy) * sin_e * sin_t
        )

        gznew = gz * cos_t + gxy * cos_e * sin_t

    return gxnew, gynew, gznew


@njit
def compute_collisions_numba(vel, vel1, theta, eps, m1, m2, pcut1_2, pcut2_2):
    n = vel.shape[0]

    vel_out = np.empty_like(vel)
    vel1_out = np.empty_like(vel1)

    mask = np.zeros(n, dtype=np.bool_)

    m_sum = m1 + m2
    alpha = m2 / m_sum
    beta = m1 / m_sum

    for i in range(n):
        vx, vy, vz = vel[i]
        v1x, v1y, v1z = vel1[i]

        # относительная скорость
        gx = v1x - vx
        gy = v1y - vy
        gz = v1z - vz

        gxnew, gynew, gznew = get_g_new_numba(gx, gy, gz, theta[i], eps[i])

        # центр масс (с массами!)
        cx = (m1 * vx + m2 * v1x) / m_sum
        cy = (m1 * vy + m2 * v1y) / m_sum
        cz = (m1 * vz + m2 * v1z) / m_sum

        # новые скорости (с коэффициентами!)
        v_out_x = cx - alpha * gxnew
        v_out_y = cy - alpha * gynew
        v_out_z = cz - alpha * gznew

        v1_out_x = cx + beta * gxnew
        v1_out_y = cy + beta * gynew
        v1_out_z = cz + beta * gznew

        # фильтр
        # входные импульсы
        pin1 = (m1 * vx) ** 2 + (m1 * vy) ** 2 + (m1 * vz) ** 2
        pin2 = (m2 * v1x) ** 2 + (m2 * v1y) ** 2 + (m2 * v1z) ** 2

        # выходные импульсы
        pout1 = (m1 * v_out_x) ** 2 + (m1 * v_out_y) ** 2 + (m1 * v_out_z) ** 2
        pout2 = (m2 * v1_out_x) ** 2 + (m2 * v1_out_y) ** 2 + (m2 * v1_out_z) ** 2

        # ВАЖНО: фильтр симметричный
        if pin1 < pcut1_2 and pin2 < pcut2_2 and pout1 < pcut1_2 and pout2 < pcut2_2:
            vel_out[i, 0] = v_out_x
            vel_out[i, 1] = v_out_y
            vel_out[i, 2] = v_out_z

            vel1_out[i, 0] = v1_out_x
            vel1_out[i, 1] = v1_out_y
            vel1_out[i, 2] = v1_out_z

            mask[i] = True

    return vel, vel1, vel_out, vel1_out, mask
