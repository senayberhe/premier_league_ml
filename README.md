# Premier League Champion Forecasting — Python & Machine Learning

A complete educational project that estimates Premier League championship probabilities using historical results, time-safe Elo and rolling-form features, two Poisson goal models, and Monte Carlo league simulations. It also includes a season-by-season analysis of Manchester United's Premier League record.

**This repository contains no real forecasts.** `synthetic_demo.py` uses made-up clubs and scores. The real-data forecast downloads current public CSVs when you run it online, and the availability and quality of those feeds can change.

## What's in this repository

| File | What it is |
| --- | --- |
| `premier_league_predictor.py` | The forecasting pipeline: download data, build features, train goal models, simulate the season. |
| `synthetic_demo.py` | Runs the whole pipeline offline on 20 fictional clubs. |
| `Premier_League_ML_Lesson.ipynb` | Step-by-step lesson notebook built on the synthetic data. |
| `test_predictor.py` | Automated tests for the forecast (see [Testing](#testing)). |
| `man_utd/` | The Manchester United analysis, with its own [README](man_utd/README.md): script, season data, findings, chart and tests. |

## Quick start (Mac, Windows, Linux)

This project uses [uv](https://docs.astral.sh/uv/getting-started/installation/). Packages are listed in `pyproject.toml` and their exact versions are pinned in `uv.lock`.

```bash
uv sync                        # create .venv and install the exact locked versions
uv run pytest -q
uv run python synthetic_demo.py
```

For the other commands in this README, either put `uv run` in front of them as shown, or activate the environment first (`source .venv/bin/activate` on macOS / Linux, `.venv\Scripts\Activate.ps1` on Windows PowerShell).

The offline demo verifies the entire pipeline without any internet, using 20 fictional teams and a complete 380-match fixture list. Its champion probabilities **are not** real Premier League title predictions.

To add a package, use `uv add <name>` (or `uv add --dev <name>` for development tools such as pytest) rather than editing `pyproject.toml` by hand.

## Real 2026/27 title forecast (requires internet)

```bash
uv run python premier_league_predictor.py --as-of YYYY-MM-DD --simulations 10000 --output champion_probabilities.csv
```

- `--as-of` is **the last fully completed day** (local football date). It defaults to yesterday, because today's results might not be final yet. Pass a date to forecast from an earlier point in the season.
- `--first-season 2017` uses 2017/18 through 2025/26 as historical seasons.
- `--current-season 2026` targets the 2026/27 Premier League.
- `--simulations 10000` generates 10,000 possible completions of the remaining schedule.
- Before forecasting, it runs a **rolling backtest** on the last 5 completed seasons (change with `--backtest-seasons`). Each season is predicted by a model trained only on the seasons before it, and scored against a naive baseline that knows nothing about the teams. It then refits the models on all results known by the cutoff.
- It reports probabilities, average final points, finish position, and five next-fixture 1X2 forecasts; it exports a CSV.
- A valid, complete 380-fixture schedule with precisely 20 clubs is required. If sources are unavailable or inconsistent, the script stops with an error instead of inventing matches.
- It lists clubs that have no earlier seasons in the data; they start at an average Elo rating. Normally these are only promoted clubs. If more than 3 are listed, it warns: a club is probably spelled differently in the two sources, so add the missing spelling to `TEAM_ALIASES` in `premier_league_predictor.py`.

## Guided notebook

Open `Premier_League_ML_Lesson.ipynb` in VS Code and pick the project's `.venv` as the kernel, or run `uv run jupyter lab`. It follows: league rules → goal probabilities → leakage-safe features → holdout evaluation → 10,000 simulated seasons → chart → exercises. It runs fully offline.

## Manchester United historical analysis

A season-by-season look at Manchester United in the Premier League, comparing Ferguson's era (through 2012-13) with the seasons since. Everything for it, including how to run it and where the data comes from, is in [`man_utd/README.md`](man_utd/README.md). Quick start:

```bash
uv run python man_utd/man_utd_analysis.py
```

## Testing

```bash
uv run pytest -q
```

All tests run offline in a few seconds.

- `test_predictor.py` checks the match probabilities, points table, schedule handling, the absence of look-ahead in features, goal-model training, and the season simulation, using synthetic data.
- `man_utd/test_man_utd_analysis.py` runs on the real United CSV; see [`man_utd/README.md`](man_utd/README.md#testing).

The real-data forecast is tested end to end with the download replaced by synthetic data. The download itself, and the live data sources, are not tested.

## Key terms

- **Target:** full-time home and away goals (`FTHG`, `FTAG`).
- **Features:** pre-match strength (Elo) and last-five match form. Never use final score, post-match shots, or final standings to predict a prior kickoff.
- **Poisson GLM:** `log(expected_goals) = beta0 + beta1*x1 + ...`; predicts nonnegative mean goal rate per team.
- **Skellam:** difference of two independent Poisson counts; converts expected goals to home/draw/away probabilities.
- **Monte Carlo:** repeatedly samples all remaining results and recalculates points, goal difference, goals scored, champion.
- **Out-of-sample evaluation:** model sees only earlier seasons; evaluation uses a later, completely held-out season.
- **Rolling backtest:** repeat the out-of-sample evaluation for several seasons in turn (train on everything before 2021/22, test on 2021/22; then train up to 2021/22, test on 2022/23; and so on). One lucky season can mislead; several cannot easily.
- **Brier skill:** `1 - model Brier / baseline Brier`, the share of the baseline's error the model removes. Above 0 means better than the baseline.
- **Brier score:** average sum of squared prediction errors across home/draw/away, smaller is better.
- **Log loss:** penalizes confident wrong predictions strongly; smaller is better.

## Limits you should know before making claims

1. Results and fixture data come from separate community/public providers with possible spelling, rescheduling or data-quality differences; check against an official source.
2. Goal totals are treated as *conditionally independent* Poisson variables. This does not capture all game-state dependence, low-score correlations, or extra-Poisson variation.
3. The team's Elo and form are held fixed across projected future fixtures; the season simulation **does not retrain** performance estimates after every simulated match.
4. Elo defaults for newly promoted clubs are crude, and historical Premier League data alone cannot fully calibrate promoted teams. Improve with Championship/transfer/player data.
5. It does not include future injuries, lineups, schedule congestion, European games, manager changes, weather, or market odds.
6. It assumes standard points and only the first three league sorting criteria: points, goal difference, goals scored. Rare further tie-breakers and point deductions are not implemented.
7. The rolling backtest scores **match** predictions across several seasons. It does not yet score **title** predictions: to assess those rigorously, run the full forecast from past as-of dates and compare the predicted champions with the real ones across many seasons.
8. Simulation sampling uncertainty is not the same as model uncertainty. 10,000 runs reduce Monte Carlo noise but do not eliminate parameter bias or data uncertainty.
9. `--as-of` is **end-of-day** and historical results may be corrected later by the provider. For strict historical reproducibility, use date-stamped or pinned provider snapshots.

## Source references

- Historical results CSVs: <https://www.football-data.co.uk/englandm.php> and `https://www.football-data.co.uk/mmz4281/2526/E0.csv` (2025/26 example).
- Current-season results and upcoming fixtures: <https://github.com/oladeeayo/open-matchday> (2026/27 paths `results_2627.csv` and `fixtures_2627.csv`; consult source terms for reuse).
- League rules and tiebreakers: <https://www.premierleague.com/en/news/58905>
- Manchester United season records: <https://www.unitedhistory.co.uk/manchester-united-season-stats.html>

Data copyright remains with its providers. This repository does not include the football-data.co.uk or open-matchday CSVs; the forecast downloads them when it runs. The only data file included is the Manchester United season table described above, in `man_utd/data/`. This project is intended for educational analysis, not gambling advice.
