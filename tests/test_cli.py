"""Check that a CLI run reproduces the public Python API and preserves prior results."""

import csv
import json
import sys
from dataclasses import asdict

import numpy as np
import pytest
from PIL import Image

from gas_relaxation import GridSpec, SimulationConfig, SimulationResult, Species, simulate
from gas_relaxation.cli import main


def test_cli_matches_python_api(tmp_path, monkeypatch):
    output = tmp_path / "run"
    args = "--steps 3 --samples 1000 --dt 0.002 --record-every 2 --seed 7 --self-collisions"
    monkeypatch.setattr(sys, "argv", ["gas-relaxation", *args.split(), "--output", str(output)])
    main()

    config = SimulationConfig(
        steps=3, samples=1000, dt=0.002, record_every=2, seed=7, include_self_collisions=True
    )
    assert json.loads((output / "config.json").read_text()) == json.loads(
        json.dumps(asdict(config))
    )
    expected = simulate(config)
    assert isinstance(expected, SimulationResult)
    with (output / "moments.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["step"]) for row in rows] == [0, 2, 3]
    for row, snapshot in zip(rows, expected.history, strict=True):
        assert float(row["time"]) == snapshot.time
        assert float(row["E_total"]) == snapshot.total_energy
        assert float(row["Htotal"]) == snapshot.total_h
        for key in ("updates_aa", "updates_bb", "updates_ab"):
            assert int(row[key]) == getattr(snapshot, key)

    with np.load(output / "distributions.npz") as data:
        for name, state in (("a", expected.a), ("b", expected.b)):
            assert isinstance(state.species, Species)
            assert isinstance(state.grid.spec, GridSpec)
            shape = state.grid.spec.shape
            np.testing.assert_array_equal(data[f"f_{name}"], state.values.reshape(shape))
            np.testing.assert_array_equal(data[f"p_{name}"], state.grid.points.reshape(*shape, 3))
    with Image.open(output / "history.png") as image:
        image.verify()


def test_cli_refuses_to_overwrite_existing_run(tmp_path, monkeypatch, capsys):
    previous = tmp_path / "moments.csv"
    previous.write_text("saved results")
    monkeypatch.setattr(sys, "argv", ["gas-relaxation", "--steps", "0", "--output", str(tmp_path)])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert "already exists" in capsys.readouterr().err
    assert previous.read_text() == "saved results"
    assert list(tmp_path.iterdir()) == [previous]
