"""Numerical experiments on spatially homogeneous gas relaxation."""

from .model import GridSpec, SimulationConfig, Species
from .simulation import SimulationResult, simulate

__all__ = ["GridSpec", "SimulationConfig", "SimulationResult", "Species", "simulate"]
