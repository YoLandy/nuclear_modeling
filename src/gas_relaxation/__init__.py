"""Numerical experiments on kinetic gas transport and relaxation."""

import sys

from .collisions import cross as integral
from .collisions import projection
from .collisions import self as self_collisions
from .grids.momentum import GridSpec
from .model import Distribution, SimulationConfig, SpatialDistribution, Species
from .postprocessing import plotting
from .solvers import homogeneous as simulation
from .solvers.channel import solve_channel
from .solvers.homogeneous import SimulationResult, simulate
from .solvers.periodic import PeriodicTransportResult, solve_periodic_transport

__all__ = [
    "Distribution",
    "GridSpec",
    "PeriodicTransportResult",
    "SimulationConfig",
    "SimulationResult",
    "SpatialDistribution",
    "Species",
    "simulate",
    "solve_channel",
    "solve_periodic_transport",
]

# Keep existing notebooks and scripts working after the module moves.
sys.modules[__name__ + ".integral"] = integral
sys.modules[__name__ + ".projection"] = projection
sys.modules[__name__ + ".self_collisions"] = self_collisions
sys.modules[__name__ + ".simulation"] = simulation
sys.modules[__name__ + ".plotting"] = plotting
