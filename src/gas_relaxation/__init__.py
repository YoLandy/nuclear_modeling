"""Numerical experiments on gas relaxation and periodic free transport."""

from .model import GridSpec, SimulationConfig, Species
from .simulation import SimulationResult, simulate
from .spatial_transport import PeriodicTransportResult, solve_periodic_transport

__all__ = [
    "GridSpec",
    "PeriodicTransportResult",
    "SimulationConfig",
    "SimulationResult",
    "Species",
    "simulate",
    "solve_periodic_transport",
]
