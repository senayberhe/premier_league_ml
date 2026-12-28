# Notebooks

Open notebooks from this folder by subject. They locate the project root automatically, so
their imports, data paths and chart exports work when launched from the repository root or
from a notebook subfolder.

## League forecast

- [Machine learning lesson](league_forecast/ml_lesson.ipynb): offline examples using synthetic
  results.

## Manchester United

- [Deep dive](man_utd/deep_dive.ipynb): historical match and performance analysis.
- [Season forecast](man_utd/season_forecast.ipynb): simulated finishes, relegation chances,
  scenarios and backtests.
- [Match predictor](man_utd/match_predictor.ipynb): next-match probabilities and walk-forward
  evaluation against bookmaker odds.

Run Jupyter from the project root with `uv run jupyter lab notebooks`.
