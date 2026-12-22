"""Plane shock in a binary monatomic gas with Maxwellian inflow."""

import json
from dataclasses import dataclass, replace
from math import ceil, isfinite, pi, sqrt
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numba import njit

from ..collisions import sample_collisions, sampleable_nodes
from ..collisions.cross import apply_transfers, collision_rates, prepare_cross
from ..collisions.self import apply_self_transfers, cutoff_mask, prepare_self, self_rates
from ..grids.momentum import Floats, GridSpec
from ..model import Distribution, Species
from ..transport.tvd import advance_tvd

# Each transport substep lasts dt / 2.
HALF_STEP_CFL = 0.7


@dataclass(frozen=True, slots=True)
class ShockSnapshot:
    time: float
    density: Floats
    temperature: Floats
    velocity: Floats


@dataclass(frozen=True, slots=True)
class ShockCheckpoint:
    """Distributions including two ghost cells per side and the state of the sampler."""

    mach: float
    cells: int
    half_length: float
    samples: int
    step: int
    dt: float
    values: tuple[Floats, Floats]
    rng_state: dict

    @property
    def time(self) -> float:
        return self.step * self.dt

    def save(self, path: Path) -> None:
        metadata = {
            "mach": float(self.mach),
            "cells": int(self.cells),
            "half_length": float(self.half_length),
            "samples": int(self.samples),
            "step": int(self.step),
            "dt": float(self.dt),
            "rng_state": self.rng_state,
        }
        # Write on the same filesystem so that replacing the last complete checkpoint is atomic.
        with TemporaryDirectory(dir=path.parent) as staging:
            temporary = Path(staging) / "checkpoint.npz"
            np.savez_compressed(
                temporary, metadata=json.dumps(metadata), a=self.values[0], b=self.values[1]
            )
            temporary.replace(path)

    @classmethod
    def load(cls, path: Path) -> "ShockCheckpoint":
        with np.load(path, allow_pickle=False) as data:
            return cls(**json.loads(data["metadata"].item()), values=(data["a"], data["b"]))


@dataclass(frozen=True, slots=True)
class ShockResult:
    x: Floats
    steps: int
    history: tuple[ShockSnapshot, ...]
    collision_balance_error: float
    checkpoint: ShockCheckpoint


def shock_reservoirs(mach):
    """Ideal monatomic mixture with Rankine–Hugoniot jumps for a stationary shock."""
    gamma = 5 / 3
    mass_a, mass_b = 0.5, 1.0
    upstream_velocity = mach * sqrt(gamma / ((mass_a + mass_b) / 2))
    compression = (gamma + 1) * mach**2 / ((gamma - 1) * mach**2 + 2)
    pressure_ratio = (2 * gamma * mach**2 - gamma + 1) / (gamma + 1)
    species = (
        Species(mass_a, 0.5, 1.0, upstream_velocity, GridSpec((22, 22, 22), 7.2)),
        Species(mass_b, 0.5, 1.0, upstream_velocity, GridSpec((28, 28, 28), 9.6)),
    )
    upstream = tuple(Distribution.maxwellian(gas) for gas in species)
    downstream = tuple(
        Distribution.maxwellian(
            replace(
                gas,
                concentration=gas.concentration * compression,
                temperature=pressure_ratio / compression,
                drift_x=upstream_velocity / compression,
            )
        )
        for gas in species
    )
    return upstream, downstream


def _proposal(upstream, downstream, allowed):
    left, right = upstream.values[allowed], downstream.values[allowed]
    # Bias toward both thermally populated regions while giving every allowed node a chance.
    weights = 0.45 * (left / left.sum() + right / right.sum()) + 0.10 / len(allowed)
    probabilities = np.zeros_like(upstream.values)
    probabilities[allowed] = weights
    return weights, probabilities


def _sample_pairs(upstream, allowed, proposals, inside, samples, rng):
    """Project the A–A, B–B and A–B samples once for all cells of the current step."""
    pairs = []
    for first, second in ((0, 0), (1, 1), (0, 1)):
        a, b = upstream[first], upstream[second]
        pa, qa = proposals[first]
        pb, qb = proposals[second]
        batch = sample_collisions(
            a,
            b,
            allowed[first],
            allowed[second],
            samples,
            rng,
            probabilities_a=pa,
            probabilities_b=pb,
        )
        if first == second:
            projected = prepare_self(a, batch, inside_cutoff=inside[first])
        else:
            projected = prepare_cross(a, b, batch)
        ia, ib = projected[:2]
        speeds = projected[-1] / (qa[ia] * qb[ib])
        pairs.append((*projected[:-1], speeds))
    return tuple(pairs)


@njit(cache=True)
def _relax_cell(a, b, aa, bb, ab, scale_a, scale_b):
    ia, ib, nodes, weights, speeds = aa
    amounts = self_rates(a, ia, ib, nodes, weights, speeds) * scale_a
    apply_self_transfers(a, ia, ib, nodes, weights, amounts)

    ia, ib, nodes, weights, speeds = bb
    amounts = self_rates(b, ia, ib, nodes, weights, speeds) * scale_b
    apply_self_transfers(b, ia, ib, nodes, weights, amounts)

    ia, ib, nodes_a, nodes_b, weights_a, weights_b, speeds = ab
    rates = collision_rates(a, b, ia, ib, nodes_a, nodes_b, weights_a, weights_b, speeds)
    apply_transfers(
        a, b, ia, ib, nodes_a, nodes_b, weights_a, weights_b, rates * scale_b, rates * scale_a
    )


@njit(cache=True)
def _relax_interior(a, b, aa, bb, ab, scale_a, scale_b):
    for index in range(2, len(a) - 2):
        _relax_cell(a[index], b[index], aa, bb, ab, scale_a, scale_b)


def advance_shock_transport(values, scratch, courant):
    """Advance one species with fixed reservoir distributions on both sides."""
    advanced, old = advance_tvd(values, scratch, courant, 1)
    # Both ghost layers stay fixed. They prescribe inflow and enter the minmod
    # slope of the adjacent cell for outgoing velocities as well.
    advanced[:2], advanced[-2:] = old[:2], old[-2:]
    return advanced, old


def _transport_half_step(values, scratch, courant):
    """One TVD step writes both new species distributions into the scratch arrays."""
    for current, buffer, nu in zip(values, scratch, courant, strict=True):
        advance_shock_transport(current, buffer, nu)
    return scratch, values


def _moment_basis(state):
    p = state.grid.points
    energy = np.einsum("ij,ij->i", p, p) / (2 * state.species.mass)
    return np.column_stack((np.ones(len(p)), p, energy)) * state.grid.cell_volume


def _cell_moments(values, bases):
    return np.stack(
        [value[2:-2] @ basis for value, basis in zip(values, bases, strict=True)], axis=1
    )


def _profile(time, cell_moments, masses):
    density = cell_moments[:, :, 0]
    momentum = cell_moments[:, :, 1:4]
    velocity = momentum / (density * masses)[:, :, None]
    energy = cell_moments[:, :, 4] - 0.5 * (momentum * velocity).sum(axis=2)
    return ShockSnapshot(time, density, 2 * energy / (3 * density), velocity[:, :, 0])


def solve_shock_wave(
    *,
    mach: float = 2.0,
    cells: int = 96,
    half_length: float = 10.0,
    duration: float = 9.0,
    samples: int = 5_000,
    seed: int = 4,
    checkpoint: ShockCheckpoint | None = None,
) -> ShockResult:
    """Advance the shock by two TVD half steps around each local relaxation step.

    On restart all settings except duration are taken from the checkpoint.
    The extra duration is rounded to the nearest whole step, with at least one step.
    """
    if checkpoint is not None:
        mach, cells = checkpoint.mach, checkpoint.cells
        half_length, samples = checkpoint.half_length, checkpoint.samples
    if not isfinite(mach) or not 1 < mach <= 3:
        raise ValueError("The preset momentum grids support Mach numbers in (1, 3].")
    if (
        not isinstance(cells, Integral)
        or cells < 4
        or cells % 2
        or not isinstance(samples, Integral)
        or samples < 1
    ):
        raise ValueError("Use an even number of at least four cells and a positive sample count.")
    if not isfinite(half_length) or not isfinite(duration) or min(half_length, duration) <= 0:
        raise ValueError("Half-length and duration must be positive and finite.")

    dx = 2 * half_length / cells
    x = (np.arange(cells) + 0.5) * dx - half_length
    upstream, downstream = shock_reservoirs(mach)
    velocities = tuple(state.grid.points[:, 0] / state.species.mass for state in upstream)
    max_speed = max(np.max(np.abs(vx)) for vx in velocities)
    max_dt = 2 * HALF_STEP_CFL / (max_speed / dx)
    if checkpoint is None:
        values = tuple(
            np.vstack(
                (
                    np.tile(left.values, (cells // 2 + 2, 1)),
                    np.tile(right.values, (cells // 2 + 2, 1)),
                )
            )
            for left, right in zip(upstream, downstream, strict=True)
        )
        steps = max(1, ceil(duration / max_dt))
        dt = duration / steps
        start_step = 0
        rng = np.random.default_rng(seed)
    else:
        dt = checkpoint.dt
        if not isfinite(dt) or dt <= 0 or dt > max_dt * (1 + 1e-12) or checkpoint.step < 0:
            raise ValueError("The checkpoint has an invalid time step or step count.")
        steps = max(1, round(duration / dt))
        start_step = checkpoint.step
        values = tuple(
            np.array(value, dtype=np.float64, order="C", copy=True) for value in checkpoint.values
        )
        for value, state in zip(values, upstream, strict=True):
            if (
                value.shape != (cells + 4, len(state.values))
                or not np.isfinite(value).all()
                or value.min() < 0
            ):
                raise ValueError("The checkpoint has an invalid distribution.")
        rng = np.random.default_rng()
        rng.bit_generator.state = checkpoint.rng_state
    scratch = tuple(np.empty_like(value) for value in values)
    courant = tuple(vx * (0.5 * dt / dx) for vx in velocities)
    bases = tuple(_moment_basis(state) for state in upstream)
    masses = np.array([state.species.mass for state in upstream])
    allowed = tuple(sampleable_nodes(state) for state in upstream)
    inside = tuple(cutoff_mask(state.grid) for state in upstream)
    proposals = tuple(
        _proposal(left, right, nodes)
        for left, right, nodes in zip(upstream, downstream, allowed, strict=True)
    )
    # Inverse proposal probabilities are applied in _sample_pairs. The other grid's
    # cell volume remains after dividing the integrated transfer by the updated grid's volume.
    scales = tuple(pi * dt * state.grid.cell_volume / (2 * samples) for state in upstream)
    history = [_profile(start_step * dt, _cell_moments(values, bases), masses)]
    balance_error = 0.0
    record_every = max(1, steps // 55)

    for step in range(1, steps + 1):
        record = step % record_every == 0 or step == steps
        values, scratch = _transport_half_step(values, scratch, courant)
        pairs = _sample_pairs(upstream, allowed, proposals, inside, samples, rng)
        if record:
            before = _cell_moments(values, bases)
        _relax_interior(*values, *pairs, *scales)
        if record:
            change = _cell_moments(values, bases) - before
            balance_error = max(
                balance_error,
                np.max(np.abs(change[:, :, 0])),
                np.max(np.abs(change[:, :, 1:].sum(axis=1))),
            )
        values, scratch = _transport_half_step(values, scratch, courant)

        if record:
            if any(not np.isfinite(value).all() or value.min() < 0 for value in values):
                raise FloatingPointError("The distribution is non-finite or negative.")
            history.append(_profile((start_step + step) * dt, _cell_moments(values, bases), masses))

    final_step = start_step + steps
    saved = ShockCheckpoint(
        mach, cells, half_length, samples, final_step, dt, values, rng.bit_generator.state
    )
    return ShockResult(x, final_step, tuple(history), float(balance_error), saved)
