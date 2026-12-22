"""Incoming traces for the isothermal channel, in units of the wall Maxwellian.

The coefficients in inflow already include dt * face_area / cell_volume.
All functions add to the new-time buffer while reading the old-time distribution.
"""

from numba import njit


@njit(cache=True, inline="always")
def add_inlet(target, old, inflow, outgoing, incoming_flux):
    """AH: impose g=1 on incoming velocities and return the net influx per volume."""
    leaving = 0.0
    for k in range(len(old)):
        target[k] += inflow[k]
        leaving += outgoing[k] * old[k]
    return incoming_flux - leaving


@njit(cache=True, inline="always")
def reduced_inlet(old, outgoing, stop):
    """At AH, symmetry pairs each outgoing velocity with a known unit inflow."""
    net = 0.0
    for k in range(stop):
        net += outgoing[k] * (1.0 - old[k])
    return net


@njit(cache=True, inline="always")
def add_reflected(target, old, inflow, permutation, stop):
    """Map velocities by specular reflection or by interchange of y and z."""
    for k in range(stop):
        target[k] += inflow[k] * old[permutation[k]]


@njit(cache=True, inline="always")
def add_diffuse_wall(target, old, inflow, wall_weights, stop):
    """Maxwell wall at T=1. All velocities enter the wall flux normalization."""
    density = 0.0
    for k in range(len(old)):
        density += wall_weights[k] * old[k]
    for k in range(stop):
        target[k] += inflow[k] * density
