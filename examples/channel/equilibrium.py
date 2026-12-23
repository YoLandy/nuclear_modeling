"""Run the open channel to a numerical plateau, with restart support."""

import argparse
from pathlib import Path

from gas_relaxation.postprocessing.equilibrium import RIGHT_DENSITY
from gas_relaxation.solvers.filling import solve_filling as run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/channel/equilibrium"))
    parser.add_argument("--nodes", type=int, default=16, help="Nodes per momentum axis")
    parser.add_argument("--cutoff", type=float, default=5.0, help="Momentum cutoff per axis")
    parser.add_argument("--resolution", type=int, default=16)
    parser.add_argument("--limit", type=int, default=450)
    parser.add_argument("--right-density", type=float, default=RIGHT_DENSITY)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--mean-only", action="store_true", help="Stop based on the downstream mean density alone."
    )
    run(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
