from typing import Dict

import numpy as np
from code_modeling2.models import DistributionFunction, Gas, MomentumGrid
from numba import njit


def init_two_gases(mass_a, mass_b, grid_a, grid_b):

    fA_vals = get_maxwellian_peak(
        grid_a.grid, mass_a, 1.0, np.array([1.0, 0.0, 0.0]), 2.0
    )
    fB_vals = get_maxwellian_peak(
        grid_b.grid, mass_b, 1.0, np.array([-1.0, 0.0, 0.0]), 1.0
    )

    fA = DistributionFunction(grid_a, mass_a, fA_vals)
    fB = DistributionFunction(grid_b, mass_b, fB_vals)

    fA.normalize()
    fB.normalize()

    return fA, fB


def init_gas_maxwell_distribution(gas: Gas, gas_grid: MomentumGrid):
    mass = gas.gas_params.mass
    T = gas.gas_params.T
    n = gas.gas_params.concentration
    xshift_u = gas.gas_params.xshift_u

    vel_grid = gas_grid.to_velocity_grid(mass).grid

    f_grid = get_maxwellian_peak(vel_grid, mass, n, T, xshift_u)

    dist = DistributionFunction(gas_grid, mass, f_grid)
    dist.normalize()
    dist.f_grid = dist.f_grid * n

    return dist


@njit
def get_maxwellian_peak(vel_grid, mass, n, T, xshift_u):
    pref = n * (mass / (2 * np.pi * T)) ** 1.5
    m2T = mass / (2 * T)

    Nx, Ny, Nz, _ = vel_grid.shape
    out = np.empty((Nx, Ny, Nz))

    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):
                vx = vel_grid[i, j, k, 0] - xshift_u
                vy = vel_grid[i, j, k, 1]
                vz = vel_grid[i, j, k, 2]

                v2 = vx * vx + vy * vy + vz * vz

                out[i, j, k] = pref * np.exp(-v2 * m2T)
    return out


@njit
def maxwellian_p(vel_grid, mass, n, u, T):
    """
    vel_grid = momentum_grid.grid  (это p!)
    """

    Nx, Ny, Nz, _ = vel_grid.shape
    out = np.empty((Nx, Ny, Nz))

    pref = n * (2.0 * np.pi * mass * T) ** (-1.5)
    inv_2mT = 1.0 / (2.0 * mass * T)

    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):

                px = vel_grid[i, j, k, 0] - mass * u[0]
                py = vel_grid[i, j, k, 1] - mass * u[1]
                pz = vel_grid[i, j, k, 2] - mass * u[2]

                p2 = px * px + py * py + pz * pz

                out[i, j, k] = pref * np.exp(-p2 * inv_2mT)

    return out


@njit
def maxwellian_3d(vel, n, u, T):
    """
    vel: (Nx,Ny,Nz,3)
    u: (3,)
    return: (Nx,Ny,Nz)
    """

    Nx, Ny, Nz, _ = vel.shape
    out = np.empty((Nx, Ny, Nz))

    pref = n * (2.0 * np.pi * T) ** (-1.5)
    inv_2T = 1.0 / (2.0 * T)

    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):

                vx = vel[i, j, k, 0] - u[0]
                vy = vel[i, j, k, 1] - u[1]
                vz = vel[i, j, k, 2] - u[2]

                v2 = vx * vx + vy * vy + vz * vz

                out[i, j, k] = pref * np.exp(-v2 * inv_2T)

    return out


@njit
def calc_E(mass, momentum_grid, f_grid):
    """
    E = ∑ f(p) * |p|^2 / (2m) * dV
    """
    Nx, Ny, Nz, _ = momentum_grid.shape

    # cell volume
    dx = momentum_grid[1, 0, 0, 0] - momentum_grid[0, 0, 0, 0]
    dy = momentum_grid[0, 1, 0, 1] - momentum_grid[0, 0, 0, 1]
    dz = momentum_grid[0, 0, 1, 2] - momentum_grid[0, 0, 0, 2]
    dV = abs(dx * dy * dz)

    E = 0.0

    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):
                px = momentum_grid[i, j, k, 0]
                py = momentum_grid[i, j, k, 1]
                pz = momentum_grid[i, j, k, 2]

                p2 = px * px + py * py + pz * pz

                E += f_grid[i, j, k] * p2

    return E * dV / (2.0 * mass)


@njit
def calc_P(mass, momentum_grid, f_grid):
    """
    P = ∑ f(p) * p * dV
    """
    Nx, Ny, Nz, _ = momentum_grid.shape

    # cell volume
    dx = momentum_grid[1, 0, 0, 0] - momentum_grid[0, 0, 0, 0]
    dy = momentum_grid[0, 1, 0, 1] - momentum_grid[0, 0, 0, 1]
    dz = momentum_grid[0, 0, 1, 2] - momentum_grid[0, 0, 0, 2]
    dV = abs(dx * dy * dz)

    Px = 0.0
    Py = 0.0
    Pz = 0.0

    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):
                f = f_grid[i, j, k]

                Px += f * momentum_grid[i, j, k, 0]
                Py += f * momentum_grid[i, j, k, 1]
                Pz += f * momentum_grid[i, j, k, 2]

    Px *= dV
    Py *= dV
    Pz *= dV

    return Px, Py, Pz


@njit
def calc_H(mass, momentum_grid, f_grid):
    """
    H = ∫ f log f dp
    """
    Nx, Ny, Nz, _ = momentum_grid.shape

    # cell volume
    dx = momentum_grid[1, 0, 0, 0] - momentum_grid[0, 0, 0, 0]
    dy = momentum_grid[0, 1, 0, 1] - momentum_grid[0, 0, 0, 1]
    dz = momentum_grid[0, 0, 1, 2] - momentum_grid[0, 0, 0, 2]
    dV = abs(dx * dy * dz)

    H = 0.0

    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):
                f = f_grid[i, j, k]
                if f > 0.0:
                    H += f * np.log(f)

    return H * dV


@njit
def calc_C(mass, momentum_grid, f_grid):
    Nx, Ny, Nz, _ = momentum_grid.shape

    # cell volume
    dx = momentum_grid[1, 0, 0, 0] - momentum_grid[0, 0, 0, 0]
    dy = momentum_grid[0, 1, 0, 1] - momentum_grid[0, 0, 0, 1]
    dz = momentum_grid[0, 0, 1, 2] - momentum_grid[0, 0, 0, 2]
    dV = abs(dx * dy * dz)

    C = 0.0

    for i in range(Nx):
        for j in range(Ny):
            for k in range(Nz):
                C += f_grid[i, j, k]

    return C * dV


def calc_metrix(dist: DistributionFunction) -> Dict[str, float]:
    momentum_grid = dist.momentum_grid
    mass = dist.mass
    value_grid = dist.f_grid

    metrixes = [calc_C, calc_H, calc_P, calc_E]
    labels = ["C", "H", "P", "E"]

    return {
        label: metric(mass, momentum_grid, value_grid)
        for label, metric in zip(labels, metrixes)
    }
