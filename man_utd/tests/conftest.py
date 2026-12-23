"""Let the tests import the modules in ../analysis, and the league forecast they build on,
by name."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # the man_utd folder
sys.path.insert(0, str(ROOT.parent / "league_forecast"))
sys.path.insert(0, str(ROOT / "analysis"))
