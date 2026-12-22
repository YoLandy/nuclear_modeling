"""Build a standalone HTML viewer for one or two saved channel simulations."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from gas_relaxation.postprocessing.streamlines import archive_grid, long_fields, snapshot

TEMPLATE = Path(__file__).with_name("streamlines_3d.html")


def _compact(frame):
    """Store only the sign of axial speed and six significant digits of speed."""
    for line in frame["lines"]:
        for point in line:
            point[3] = (point[3] > 0) - (point[3] < 0)
            point[4] = float(f"{point[4]:.6g}")
    for point in frame["cloud"]:
        point[3] = float(f"{point[3]:.6g}")
    return frame


def _series(source, continuation=None):
    resolution = int(source["resolution"])
    centers, volumes = source["centers"], source["volumes"]
    if continuation is None:
        times = source["times"]
        density, velocity = source["density"], source["velocity"]
    else:
        times, density, velocity = long_fields(source, continuation)
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Expected a non-empty, strictly increasing array of finite times.")
    frames = [
        _compact(snapshot(centers, volumes, n, u, resolution, t))
        for t, n, u in zip(times, density, velocity, strict=True)
    ]
    nodes, _ = archive_grid(source)
    return {"nodes": nodes, "frames": frames}


def write_viewer(source: Path, output: Path, second: Path | None = None) -> None:
    """Merge matching resolutions or let the user switch between two grids."""
    with ExitStack() as stack:
        first = stack.enter_context(np.load(source))
        other = stack.enter_context(np.load(second)) if second else None
        resolution = int(first["resolution"])
        if other is not None and int(other["resolution"]) != resolution:
            series = {resolution: _series(first), int(other["resolution"]): _series(other)}
        else:
            series = {resolution: _series(first, other)}

    data = json.dumps(series, separators=(",", ":"), allow_nan=False)
    html = TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", data)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Channel fields.npz")
    parser.add_argument("second", type=Path, nargs="?", help="Continuation or a different grid")
    parser.add_argument("--output", type=Path, help="Default: flow.html beside the source archive")
    args = parser.parse_args(argv)
    output = args.output or args.source.with_name("flow.html")
    if output.resolve() in {path.resolve() for path in (args.source, args.second) if path}:
        parser.error("The output path must differ from the input archives.")
    write_viewer(args.source, output, args.second)
    print(output)


if __name__ == "__main__":
    main()
