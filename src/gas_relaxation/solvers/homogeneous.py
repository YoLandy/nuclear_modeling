"""Public entry point for the homogeneous relaxation experiment."""

from dataclasses import dataclass, field
from math import pi

import numpy as np

from ..collisions import sample_collisions, sampleable_nodes
from ..collisions.cross import advance as advance_cross
from ..collisions.self import advance_self, cutoff_mask
from ..diagnostics import Moments, moments
from ..model import Distribution, Floats, SimulationConfig


@dataclass(frozen=True, slots=True)
class Snapshot:
    step: int
    time: float
    a: Moments
    b: Moments
    total_updates: int
    updates_aa: int = 0
    updates_bb: int = 0

    @property
    def total_energy(self) -> float:
        return self.a.energy + self.b.energy

    @property
    def total_h(self) -> float:
        return self.a.h + self.b.h

    @property
    def updates_ab(self) -> int:
        return self.total_updates - self.updates_aa - self.updates_bb


@dataclass(frozen=True, slots=True)
class DistributionSnapshot:
    step: int
    a: Floats
    b: Floats


@dataclass(slots=True)
class SimulationResult:
    a: Distribution
    b: Distribution
    history: list[Snapshot]
    distribution_history: list[DistributionSnapshot] = field(default_factory=list)


def combined_scale(a: Distribution, b: Distribution, config: SimulationConfig) -> float:
    """Volume-integrated coefficient used by the local combined experiment."""
    sphere_fraction = pi / 6
    n_a = sphere_fraction * len(a.grid.points)
    n_b = sphere_fraction * len(b.grid.points)
    return (
        pi * n_a * n_b * a.grid.cell_volume * b.grid.cell_volume * config.dt / (2 * config.samples)
    )


_DEFAULT_CONFIG = SimulationConfig()


def simulate(
    config: SimulationConfig = _DEFAULT_CONFIG, *, capture_distributions: bool = False
) -> SimulationResult:
    """Evolve both gases, optionally retaining distributions at recorded steps."""
    a = Distribution.maxwellian(config.species_a)
    b = Distribution.maxwellian(config.species_b)
    history = [Snapshot(0, 0.0, moments(a), moments(b), 0)]
    frames = (
        [DistributionSnapshot(0, a.values.copy(), b.values.copy())] if capture_distributions else []
    )
    if config.steps == 0:
        return SimulationResult(a, b, history, frames)

    rng = np.random.default_rng(config.seed)
    allowed_a, allowed_b = sampleable_nodes(a), sampleable_nodes(b)
    if config.include_self_collisions:
        scale_aa = combined_scale(a, a, config)
        scale_bb = combined_scale(b, b, config)
        scale_ab = combined_scale(a, b, config)
        inside_a, inside_b = cutoff_mask(a.grid), cutoff_mask(b.grid)
    else:
        reference = sample_collisions(a, b, allowed_a, allowed_b, config.samples, rng)
        count = len(reference.incoming_a)
        if count == 0:
            raise RuntimeError(
                "The reference sample contains no valid collisions. Increase samples."
            )
        scale_ab = (
            pi * config.dt * a.grid.cell_volume * b.grid.cell_volume * count**2 / len(a.grid.points)
        )

    updates_aa, updates_bb, updates_ab = 0, 0, 0
    for step in range(1, config.steps + 1):
        if config.include_self_collisions:
            batch_aa = sample_collisions(a, a, allowed_a, allowed_a, config.samples, rng)
            batch_bb = sample_collisions(b, b, allowed_b, allowed_b, config.samples, rng)
            updates_aa += advance_self(a, batch_aa, scale_aa, inside_cutoff=inside_a)
            updates_bb += advance_self(b, batch_bb, scale_bb, inside_cutoff=inside_b)
        batch = sample_collisions(a, b, allowed_a, allowed_b, config.samples, rng)
        updates_ab += advance_cross(a, b, batch, scale_ab)
        if step % config.record_every == 0 or step == config.steps:
            total_updates = updates_aa + updates_bb + updates_ab
            history.append(
                Snapshot(
                    step,
                    step * config.dt,
                    moments(a),
                    moments(b),
                    total_updates,
                    updates_aa,
                    updates_bb,
                )
            )
            if capture_distributions:
                frames.append(DistributionSnapshot(step, a.values.copy(), b.values.copy()))

    return SimulationResult(a, b, history, frames)
