"""Structural checks on the saved notebooks, which an editor can damage without any test
of the Python modules noticing."""
import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = sorted((PROJECT_ROOT / "notebooks").rglob("*.ipynb"))


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_cells_are_not_duplicated(path):
    # Regression: an editor once copied the forecast notebook's relegation-chart cell over the
    # main forecast cell, keeping the same cell id. The saved outputs still looked fine, but
    # running the notebook from the top failed because the forecast was never computed.
    cells = json.loads(path.read_text())["cells"]
    ids = [cell.get("id") for cell in cells]
    assert len(ids) == len(set(ids)), f"{path.name} has duplicate cell ids"
    code = ["".join(cell["source"]).strip() for cell in cells if cell["cell_type"] == "code"]
    code = [source for source in code if source]
    assert len(code) == len(set(code)), f"{path.name} has two identical code cells"


def test_season_forecast_notebook_computes_the_forecast():
    path = PROJECT_ROOT / "notebooks" / "man_utd" / "season_forecast.ipynb"
    sources = ["".join(c["source"]) for c in json.loads(path.read_text())["cells"]]
    assert any(s.startswith("forecast = plp.forecast_remaining") for s in sources)
