from typing import Tuple

import numpy as np
from code_modeling2.models import Collisions, DistributionFunction, ProjectionStencil
from numba import njit, prange


def add_weights(stencil: ProjectionStencil) -> ProjectionStencil:
    weights = compute_weights_numba(stencil.s)

    return ProjectionStencil(
        momentum_grid=stencil.momentum_grid,
        center_idx=stencil.center_idx,
        s=stencil.s,
        stencil_idx=stencil.stencil_idx,
        weights=weights,
    )


@njit
def compute_weights_numba(s):
    n = s.shape[0]

    weights = np.empty((n, 5))

    for i in range(n):
        sx = s[i, 0]
        sy = s[i, 1]
        sz = s[i, 2]

        ax = abs(sx)
        ay = abs(sy)
        az = abs(sz)

        p = ax + ay + az
        q = sx * sx + sy * sy + sz * sz

        r5 = -(p - q) / 6.0
        r0 = 1.0 - p / 3.0 - 2.0 * q / 3.0

        ri = ax + r5
        rj = ay + r5
        rk = az + r5

        weights[i, 0] = r0
        weights[i, 1] = ri
        weights[i, 2] = rj
        weights[i, 3] = rk
        weights[i, 4] = r5

    return weights


def check_conservation(
    projection_stencils: ProjectionStencil, moments: np.ndarray, atol=1e-13
):
    """checks conservation laws as sum ri = 1, sum pi*ri = p, sum pi**2 ri = p**2

    Args:
        projection_stencils (ProjectionStencil): _description_
        moments (np.ndarray): _description_
        atol (_type_, optional): _description_. Defaults to 1e-10.

    Raises:
        ValueError: _description_
        ValueError: _description_
        ValueError: _description_

    Returns:
        _type_: _description_
    """

    weights = projection_stencils.weights  # (N, 5)
    stencil_p = projection_stencils.stencil_momenta  # (N, 5, 3)

    if weights is None:
        raise ValueError("Weights are not computed")

    # --- 1. масса
    mass_err = np.abs(weights.sum(axis=1) - 1.0)

    # --- 2. импульс
    momentum_proj = (weights[..., None] * stencil_p).sum(axis=1)
    momentum_err = np.linalg.norm(momentum_proj - moments, axis=1)

    # --- 3. энергия
    p2_proj = (weights * (stencil_p**2).sum(axis=2)).sum(axis=1)
    p2_true = (moments**2).sum(axis=1)
    energy_err = np.abs(p2_proj - p2_true)

    # --- проверки
    if (mass_err > atol).any():
        raise ValueError(f"Mass conservation failed, max error = {mass_err.max()}")

    if (momentum_err > atol).any():
        raise ValueError(
            f"Momentum conservation failed, max error = {momentum_err.max()}"
        )

    if (energy_err > atol).any():
        raise ValueError(f"Energy conservation failed, max error = {energy_err.max()}")

    # print("MASS ERROR: ", mass_err.max())
    # print("MOMENT ERROR: ", momentum_err.max())
    # print("E ERROR: ", energy_err.max())

    return True


def update_f_from_dij(
    fA: DistributionFunction,
    fB: DistributionFunction,
    stencils_a: ProjectionStencil,
    stencils_b: ProjectionStencil,
    collisions: Collisions,
    dij: np.ndarray,
    dji: np.ndarray,
    CA: float,
    CB: float,
):
    mass_a, mass_b = fA.mass, fB.mass
    alphas_index = collisions.dots_a.momentum_indexes.indexes  # (N, 3)
    betas_index = collisions.dots_b.momentum_indexes.indexes

    idx_a = stencils_a.stencil_idx  # (N,5,3)
    idx_b = stencils_b.stencil_idx
    ra = stencils_a.weights
    rb = stencils_b.weights

    assert ra is not None
    assert rb is not None

    f_A, f_B, dP_A, dP_B, dE_A, dE_B = scatter_update(
        fA.f_grid,
        fB.f_grid,
        alphas_index,
        betas_index,
        idx_a,
        idx_b,
        ra,
        rb,
        dij,
        dji,
        CA,
        CB,
        stencils_a.momentum_grid.grid,
        stencils_b.momentum_grid.grid,
        mass_a,
        mass_b,
    )

    # print("ΔP_A:", dP_A)
    # print("ΔP_B:", dP_B)
    # print("ΔE_A:", dE_A)
    # print("ΔE_B:", dE_B)
    # print("TOTAL ΔE:", dE_A + dE_B)
    # print("TOTAL ΔP:", dP_A + dP_B)
    return f_A, f_B


@njit
def scatter_update(
    fA,
    fB,
    alphas_index,
    betas_index,
    idx_a,
    idx_b,
    ra,
    rb,
    dij,
    dji,
    CA,
    CB,
    grid_A,
    grid_B,
    mass_a,
    mass_b,
):

    dxA = grid_A[1, 0, 0, 0] - grid_A[0, 0, 0, 0]
    dyA = grid_A[0, 1, 0, 1] - grid_A[0, 0, 0, 1]
    dzA = grid_A[0, 0, 1, 2] - grid_A[0, 0, 0, 2]
    dVA = abs(dxA * dyA * dzA)

    dxB = grid_B[1, 0, 0, 0] - grid_B[0, 0, 0, 0]
    dyB = grid_B[0, 1, 0, 1] - grid_B[0, 0, 0, 1]
    dzB = grid_B[0, 0, 1, 2] - grid_B[0, 0, 0, 2]
    dVB = abs(dxB * dyB * dzB)

    N = dij.shape[0]

    fA_new = fA.copy()
    fB_new = fB.copy()

    dP_A = np.zeros(3)
    dP_B = np.zeros(3)

    dE_A = 0.0
    dE_B = 0.0

    for i in prange(N):
        ax, ay, az = alphas_index[i]
        bx, by, bz = betas_index[i]

        deltaA = dij[i] * CA
        deltaB = dji[i] * CB

        if fA_new[ax, ay, az] - deltaA < 0:
            continue
        if fB_new[bx, by, bz] - deltaB < 0:
            continue

        valid = True
        for a in range(5):
            iax, iay, iaz = idx_a[i, a]
            ibx, iby, ibz = idx_b[i, a]

            wA = ra[i, a] * deltaA
            wB = rb[i, a] * deltaB

            if fA_new[iax, iay, iaz] + wA < 0:
                valid = False
                break
            if fB_new[ibx, iby, ibz] + wB < 0:
                valid = False
                break

        if not valid:
            continue

        # ===== УДАЛЕНИЕ =====
        pA = grid_A[ax, ay, az]
        pB = grid_B[bx, by, bz]

        fA_new[ax, ay, az] -= deltaA
        fB_new[bx, by, bz] -= deltaB

        # вклад
        dP_A -= deltaA * pA
        dP_B -= deltaB * pB

        dE_A -= deltaA * (pA[0] ** 2 + pA[1] ** 2 + pA[2] ** 2) / (2 * mass_a) * dVA
        dE_B -= deltaB * (pB[0] ** 2 + pB[1] ** 2 + pB[2] ** 2) / (2 * mass_b) * dVB

        # ===== ДОБАВЛЕНИЕ =====
        for a in range(5):
            iax, iay, iaz = idx_a[i, a]
            ibx, iby, ibz = idx_b[i, a]

            wA = ra[i, a] * deltaA
            wB = rb[i, a] * deltaB

            pA_new = grid_A[iax, iay, iaz]
            pB_new = grid_B[ibx, iby, ibz]

            fA_new[iax, iay, iaz] += wA
            fB_new[ibx, iby, ibz] += wB

            dP_A += wA * pA_new
            dP_B += wB * pB_new

            dE_A += (
                wA * (pA_new[0] ** 2 + pA_new[1] ** 2 + pA_new[2] ** 2) / (2 * mass_a)
            ) * dVA
            dE_B += (
                wB * (pB_new[0] ** 2 + pB_new[1] ** 2 + pB_new[2] ** 2) / (2 * mass_b)
            ) * dVB

    return fA_new, fB_new, dP_A, dP_B, dE_A, dE_B


def calc_dij(
    f_a: DistributionFunction,
    f_b: DistributionFunction,
    collisions: Collisions,
    stencils_a: ProjectionStencil,
    stencils_b: ProjectionStencil,
) -> np.ndarray:

    p_a = collisions.dots_a.momentum_indexes
    p_b = collisions.dots_b.momentum_indexes

    # print(collisions.dots_a.mass, collisions.dots_b.mass)

    f_a_at_pa = f_a.get_by_indicies(p_a)  # (N,)
    f_b_at_pa = f_b.get_by_indicies(p_b)  # (N,)

    f_a_at_ra = f_a.get_values_for_stencil_index(stencils_a.stencil_idx)  # (N,5)
    f_b_at_ra = f_b.get_values_for_stencil_index(stencils_b.stencil_idx)  # (N,5)

    ra_a = stencils_a.weights
    ra_b = stencils_b.weights

    assert ra_a is not None
    assert ra_b is not None

    v_a = collisions.dots_a.velocity_indexes.velocity_values
    v_b = collisions.dots_b.velocity_indexes.velocity_values

    rel_norms = np.linalg.norm(v_a - v_b, axis=1)

    eps = 1e-15

    mask = (
        (f_a_at_pa > eps)
        & (f_b_at_pa > eps)
        & (f_a_at_ra.max(axis=1) > eps)
        & (f_b_at_ra.max(axis=1) > eps)
    )

    # считаем только там где есть смысл
    fifj_out = np.zeros_like(f_a_at_pa)
    fifj_out[mask] = calc_fifjout(
        ra_a[mask],
        f_a_at_ra[mask],
        ra_b[mask],
        f_b_at_ra[mask],
    )

    fifj_in = f_a_at_pa * f_b_at_pa

    dij = np.zeros_like(fifj_in)
    dij[mask] = (fifj_in[mask] - fifj_out[mask]) * rel_norms[mask]

    # print("rel norms max", rel_norms[mask].max())

    return dij


@njit
def calc_fifjout(ra_a, f_a_st, ra_b, f_b_st):
    """
    ra_a, ra_b: (N, 5)
    f_a_st, f_b_st: (N, 5)
    """

    n = f_a_st.shape[0]
    out = np.empty(n, dtype=np.float64)

    eps = 1e-300

    for i in range(n):
        sa = 0.0
        sb = 0.0

        for k in prange(5):
            fa = f_a_st[i, k]
            fb = f_b_st[i, k]

            if fa < eps:
                fa = eps
            if fb < eps:
                fb = eps

            sa += ra_a[i, k] * np.log(fa)
            sb += ra_b[i, k] * np.log(fb)

        out[i] = np.exp(sa + sb)

    return out
