"""Plots shared by the CLI and the example notebook."""

from collections.abc import Sequence

from ..solvers.homogeneous import Snapshot


def plot_history(history: Sequence[Snapshot]):
    import matplotlib.pyplot as plt

    time = [row.time for row in history]
    fig, (energy, total_energy, total_h) = plt.subplots(
        1, 3, figsize=(11, 3.5), layout="constrained"
    )
    energy.plot(time, [row.a.energy for row in history], label="A")
    energy.plot(time, [row.b.energy for row in history], label="B")
    energy.legend()
    energy.set_title("Энергия компонентов")

    initial_energy = history[0].total_energy
    total_energy.plot(time, [row.total_energy - initial_energy for row in history])
    total_energy.set_title("Изменение полной энергии")

    total_h.plot(time, [row.total_h for row in history])
    total_h.set_title("Суммарная H-функция")

    for ax in (energy, total_energy, total_h):
        ax.set_xlabel("Безразмерное время")
        ax.grid(alpha=0.25)
    return fig
