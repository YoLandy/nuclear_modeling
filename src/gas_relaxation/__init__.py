"""Numerical experiments on gas relaxation."""

import sys

from .collisions import cross as integral
from .collisions import projection
from .collisions import self as self_collisions
from .grids.momentum import GridSpec
from .model import SimulationConfig, Species
from .postprocessing import plotting
from .solvers import homogeneous as simulation
from .solvers.homogeneous import SimulationResult, simulate

__all__ = ["GridSpec", "SimulationConfig", "SimulationResult", "Species", "simulate"]

# Keep existing notebooks and scripts working after the module moves.
sys.modules[__name__ + ".integral"] = integral
sys.modules[__name__ + ".projection"] = projection
sys.modules[__name__ + ".self_collisions"] = self_collisions
sys.modules[__name__ + ".simulation"] = simulation
sys.modules[__name__ + ".plotting"] = plotting
