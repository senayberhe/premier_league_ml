"""Expose both source areas to the small, direct-module test imports."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src" / "league_forecast"))
sys.path.insert(0, str(ROOT / "src" / "man_utd"))
