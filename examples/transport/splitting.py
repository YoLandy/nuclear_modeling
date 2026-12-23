"""Show the transport and collision substeps on a periodic line."""

import argparse
from dataclasses import replace
from math import ceil
from pathlib import Path

import matplotlib
import numpy as np

from gas_relaxation.collisions import sample_collisions, sampleable_nodes
from gas_relaxation.collisions.self import advance_self, cutoff_mask
from gas_relaxation.diagnostics import moments
from gas_relaxation.grids.momentum import GridSpec
from gas_relaxation.model import Distribution, SimulationConfig, Species
from gas_relaxation.solvers.homogeneous import combined_scale
from gas_relaxation.transport.tvd import advance_tvd


def local_invariants(species, grid, values):
    result = []
    for row in values:
        local = moments(Distribution(species, grid, row))
        result.append((local.concentration, *local.momentum, local.energy))
    return np.array(result)


def momentum_profile(grid, values):
    dp_yz = grid.spacing[1] * grid.spacing[2]
    return values.reshape(grid.spec.shape).sum(axis=(1, 2)) * dp_yz


def save_animation(output, x, px, cell, transport_frames, collision_frames):
    import matplotlib.pyplot as plt
    from PIL import Image

    initial_density, initial_profile = transport_frames[0]
    transported_density, transported_profile = transport_frames[-1]
    timeline = [("Начальное состояние", initial_density, initial_profile, False, 900)]
    timeline.extend(
        ("1. Пространственный перенос (TVD minmod)", density, profile, False, 130)
        for density, profile in transport_frames[1:-1]
    )
    timeline.append(
        (
            "После переноса, перед столкновениями",
            transported_density,
            transported_profile,
            False,
            1400,
        )
    )
    timeline.extend(
        ("2. Локальная релаксация (двухточечная проекция)", transported_density, profile, True, 100)
        for profile in collision_frames[:-1]
    )
    timeline.append(("После столкновений", transported_density, collision_frames[-1], True, 1800))

    fig, (space, momentum) = plt.subplots(1, 2, figsize=(10.5, 4), dpi=100)
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.15, top=0.80, wspace=0.22)
    title = fig.suptitle(timeline[0][0], y=0.95)
    transport_color, collision_color = "#246a91", "#ad542b"
    space.plot(x, initial_density, "--", color="0.55", label="До переноса")
    (density_line,) = space.plot(
        x, initial_density, color=transport_color, lw=2, label="Текущий профиль"
    )
    space.axvline(x[cell], color="0.7", ls=":", lw=1.2)
    space.set(
        xlabel=r"Координата $x$",
        ylabel=r"Концентрация $n(x)$",
        xlim=(0, 1),
        ylim=(0.25, 1.8),
        title="Профиль концентрации",
    )
    (reference_line,) = momentum.plot(px, initial_profile, "--", color="0.55", label="До переноса")
    (profile_line,) = momentum.plot(
        px, initial_profile, "o-", color=collision_color, lw=1.8, ms=3, label="Текущий профиль"
    )
    cell_position = f"{x[cell]:.3f}".replace(".", ",")
    momentum.set(
        xlabel=r"Импульс $p_x$",
        ylabel=r"Распределение $F(p_x)$",
        xlim=(-3.5, 3.5),
        ylim=(0, 1),
        title=f"Распределение в ячейке x = {cell_position}",
    )
    for ax in (space, momentum):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
    space.legend(frameon=False, fontsize=9, loc="upper right")
    reference_label = momentum.legend(frameon=False, fontsize=9, loc="upper left").get_texts()[0]

    images, durations = [], []
    for stage, density, profile, collision, duration in timeline:
        title.set_text(stage)
        density_line.set_ydata(density)
        profile_line.set_ydata(profile)
        reference_line.set_ydata(transported_profile if collision else initial_profile)
        reference_label.set_text("До столкновений" if collision else "До переноса")
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB"))
        durations.append(duration)
    plt.close(fig)

    palette = images[-1].quantize(colors=128)
    frames = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in images]
    frames[0].save(
        output, format="GIF", save_all=True, append_images=frames[1:], duration=durations, loop=0
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/transport/splitting"))
    parser.add_argument(
        "--gif", action="store_true", help="Also save an animation of both substeps."
    )
    parser.add_argument(
        "--samples", type=int, default=12_000, help="Number of samples per collision step."
    )
    args = parser.parse_args()

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells, length, dt = 64, 1.0, 0.13
    centre = 0.34
    dx = length / cells
    x = (np.arange(cells) + 0.5) * dx
    cell = int(np.argmin(np.abs(x - centre)))
    gas = Species(1.0, 1.0, 0.21, 1.35, GridSpec((22, 22, 22), 5.4))
    right = Distribution.maxwellian(gas)
    left = Distribution.maxwellian(replace(gas, drift_x=-gas.drift_x))
    grid = right.grid
    vx = grid.points[:, 0] / gas.mass
    two_peaks = 0.60 * right.values + 0.40 * left.values
    amplitude = 0.68 * np.sinc(dx / length)
    wave_number = 2 * np.pi / length
    initial = (1 + amplitude * np.cos(wave_number * (x - centre)))[:, None] * two_peaks

    transport_steps = ceil(dt * np.max(np.abs(vx)) / (0.85 * dx))
    courant = vx * dt / (transport_steps * dx)
    transported, scratch = initial.copy(), np.empty_like(initial)
    transport_frames = []
    frame_stride = 3 if args.gif else transport_steps
    for completed in range(0, transport_steps, frame_stride):
        if args.gif:
            transport_frames.append(
                (
                    transported.sum(axis=1) * grid.cell_volume,
                    momentum_profile(grid, transported[cell]),
                )
            )
        steps = min(frame_stride, transport_steps - completed)
        transported, scratch = advance_tvd(transported, scratch, courant, steps)

    collision_steps = 26
    config = SimulationConfig(samples=args.samples, dt=dt / collision_steps, seed=3)
    rng = np.random.default_rng(config.seed)
    allowed = sampleable_nodes(right)
    inside = cutoff_mask(grid)
    scale = combined_scale(right, right, config)
    relaxed = transported.copy()
    collision_frames = []
    for index, row in enumerate(relaxed):
        local = Distribution(gas, grid, row)
        for _ in range(collision_steps):
            batch = sample_collisions(local, local, allowed, allowed, config.samples, rng)
            advance_self(local, batch, scale, inside_cutoff=inside)
            if args.gif and index == cell:
                collision_frames.append(momentum_profile(grid, row))

    for values in (initial, transported, relaxed):
        if not np.isfinite(values).all() or np.any(values < 0):
            raise RuntimeError("The distribution must be finite and nonnegative.")
    initial_invariants = local_invariants(gas, grid, initial)
    before_collision = local_invariants(gas, grid, transported)
    after_collision = local_invariants(gas, grid, relaxed)
    np.testing.assert_allclose(after_collision, before_collision, atol=1e-12, rtol=0)
    initial_density = initial_invariants[:, 0]
    transported_density = before_collision[:, 0]
    relaxed_density = after_collision[:, 0]
    np.testing.assert_allclose(
        dx * before_collision.sum(axis=0), dx * initial_invariants.sum(axis=0), atol=1e-12, rtol=0
    )
    exact = (1 + amplitude * np.cos(wave_number * (x[:, None] - centre - vx * dt))) * two_peaks
    exact_density = exact.sum(axis=1) * grid.cell_volume
    density_error = np.max(np.abs(transported_density - exact_density))
    errors = np.max(np.abs(after_collision - before_collision), axis=0)

    print(
        f"Transport: max change in density = {np.max(np.abs(transported_density - initial_density)):.3e}"
    )
    print(f"Transport: max density error against exact free streaming = {density_error:.3e}")
    print(f"Collisions: max local changes in density, momentum components, energy = {errors}")
    h_before = moments(Distribution(gas, grid, transported[cell])).h
    h_after = moments(Distribution(gas, grid, relaxed[cell])).h
    print(f"Collisions at x = {x[cell]:.3f}: H = {h_before:.4f} -> {h_after:.4f}")

    fig, (space, momentum) = plt.subplots(1, 2, figsize=(10.5, 4.0), layout="constrained")
    transport_color, collision_color = "#246a91", "#ad542b"
    space.plot(x, initial_density, ls="--", color="0.45", label="До переноса")
    space.plot(x, transported_density, color=transport_color, lw=2, label="После переноса")
    space.plot(
        x,
        relaxed_density,
        "o",
        color=collision_color,
        ms=4,
        markevery=5,
        label="После столкновений",
    )
    space.axvline(x[cell], color="0.7", ls=":", lw=1.2)
    space.set(
        xlabel=r"Координата $x$",
        ylabel=r"Концентрация $n(x)$",
        xlim=(0, length),
        title="1. Пространственный перенос (TVD minmod)",
    )
    space.text(x[cell] + 0.016, 0.36, "Ячейка для графика справа", color="0.35", fontsize=8)

    px = grid.points[:, 0].reshape(grid.spec.shape)[:, 0, 0]
    for values, color, label in (
        (transported, transport_color, "До столкновений"),
        (relaxed, collision_color, "После столкновений"),
    ):
        momentum.plot(
            px, momentum_profile(grid, values[cell]), "o-", color=color, lw=1.8, ms=3, label=label
        )
    cell_position = f"{x[cell]:.3f}".replace(".", ",")
    momentum.set(
        xlabel=r"Импульс $p_x$",
        ylabel=r"Распределение $F(p_x)$",
        xlim=(-3.5, 3.5),
        ylim=(0, None),
        title=f"2. Локальная релаксация при x = {cell_position}",
    )
    for ax in (space, momentum):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
    space.legend(frameon=False, fontsize=9, loc="upper right")
    momentum.legend(frameon=False, fontsize=9, loc="upper left")

    args.output.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output / "steps.png", dpi=170)
    plt.close(fig)
    if args.gif:
        transport_frames.append((transported_density, momentum_profile(grid, transported[cell])))
        save_animation(args.output / "steps.gif", x, px, cell, transport_frames, collision_frames)


if __name__ == "__main__":
    main()
