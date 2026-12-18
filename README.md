# Premier League Champion Forecasting — Python & Machine Learning

A complete educational project that estimates Premier League championship probabilities using historical results, time-safe Elo and rolling-form features, two Poisson goal models, and Monte Carlo league simulations.

**Not a forecast backed by live outputs in this package:** `synthetic_demo.py` produces made-up clubs and scores. The real-data entry point downloads current public CSVs when you run it online. The availability and quality of the external feeds can change.

## Quick start (Mac, Windows, Linux)

This project uses [uv](https://docs.astral.sh/uv/getting-started/installation/). Packages are listed in `pyproject.toml` and their exact versions are pinned in `uv.lock`.

```bash
uv sync                        # create .venv and install the exact locked versions
uv run pytest -q
uv run python synthetic_demo.py
```

For the other commands in this README, either put `uv run` in front of them, or activate the environment first (`source .venv/bin/activate` on macOS / Linux, `.venv\Scripts\Activate.ps1` on Windows PowerShell).

The offline demo verifies the entire pipeline without any internet, using 20 fictional teams and a complete 380-match fixture list. Its champion probabilities **are not** real Premier League title predictions.

## Real 2026/27 title forecast (requires internet)

```bash
python premier_league_predictor.py --as-of 2026-11-17 --simulations 10000 --output champion_probabilities.csv
```

- Set `--as-of` to **the end of the last fully completed day** (local football date). Today's mid-day results might not be final yet.
- `--first-season 2017` uses 2017/18 through 2025/26 as historical seasons.
- `--current-season 2026` targets the 2026/27 Premier League.
- `--simulations 10000` generates 10,000 possible completions of the remaining schedule.
- The program trains a held-out 2025/26 evaluation, then refits the models on all results known by the cutoff.
- It reports probabilities, average final points, finish position, and five next-fixture 1X2 forecasts; it exports a CSV.
- A valid, complete 380-fixture schedule with precisely 20 clubs is required. If sources are unavailable or inconsistent, the script stops with an error instead of inventing matches.

## Guided notebook

Open `Premier_League_ML_Lesson.ipynb` in VS Code or Jupyter. It follows: league rules → goal probabilities → leakage-safe features → holdout evaluation → 10,000 simulated seasons → chart → exercises.

## Manchester United historical analysis

This repo also includes a Premier League season-by-season analysis of Manchester United from 1992/93 through the latest completed season, with an in-progress 2026/27 snapshot discussed separately. Read [`man_utd_findings.md`](man_utd_findings.md), inspect [`data/man_utd_premier_league_seasons.csv`](data/man_utd_premier_league_seasons.csv), or run `python man_utd_analysis.py` to print the comparison and regenerate `man_utd_trends.png`.

## Key terms

- **Target:** full-time home and away goals (`FTHG`, `FTAG`).
- **Features:** pre-match strength (Elo) and last-five match form. Never use final score, post-match shots, or final standings to predict a prior kickoff.
- **Poisson GLM:** `log(expected_goals) = beta0 + beta1*x1 + ...`; predicts nonnegative mean goal rate per team.
- **Skellam:** difference of two independent Poisson counts; converts expected goals to home/draw/away probabilities.
- **Monte Carlo:** repeatedly samples all remaining results and recalculates points, goal difference, goals scored, champion.
- **Out-of-sample evaluation:** model sees only earlier seasons; evaluation uses a later, completely held-out season.
- **Brier score:** average sum of squared prediction errors across home/draw/away, smaller is better.
- **Log loss:** penalizes confident wrong predictions strongly; smaller is better.

## Limits you should know before making claims

1. Results and fixture data come from separate community/public providers with possible spelling, rescheduling or data-quality differences; check against an official source.
2. Goal totals are treated as *conditionally independent* Poisson variables. This does not capture all game-state dependence, low-score correlations, or extra-Poisson variation.
3. The team's Elo and form are held fixed across projected future fixtures; the season simulation **does not retrain** performance estimates after every simulated match.
4. Elo defaults for newly promoted clubs are crude, and historical Premier League data alone cannot fully calibrate promoted teams. Improve with Championship/transfer/player data.
5. It does not include future injuries, lineups, schedule congestion, European games, manager changes, weather, or market odds.
6. It assumes standard points and only the first three league sorting criteria: points, goal difference, goals scored. Rare further tie-breakers and point deductions are not implemented.
7. To rigorously assess title probabilities, use **rolling historical as-of-date backtesting**, not just match-result accuracy or a single-season test. Evaluate season-level championship predictions across many seasons.
8. Simulation sampling uncertainty is not the same as model uncertainty. 10,000 runs reduce Monte Carlo noise but do not eliminate parameter bias or data uncertainty.
9. `--as-of` is **end-of-day** and historical results may be corrected later by the provider. For strict historical reproducibility, use date-stamped or pinned provider snapshots.

## Source references

- Historical results CSVs: https://www.football-data.co.uk/englandm.php and `https://www.football-data.co.uk/mmz4281/2526/E0.csv` (2025/26 example).
- Current-season results and upcoming fixtures: https://github.com/oladeeayo/open-matchday (2026/27 paths `results_2627.csv` and `fixtures_2627.csv`; consult source terms for reuse).
- League rules and tiebreakers: https://www.premierleague.com/en/news/58905

Data copyright remains with its providers. No provider CSVs are redistributed in this ZIP. This project is intended for educational analysis, not gambling advice.
