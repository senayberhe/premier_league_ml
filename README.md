# Premier League analysis — Python & machine learning

This repository contains two related analyses:

- **League forecast:** forecasts match results and simulates final Premier League tables for all clubs.
- **Manchester United:** reviews United's record since 1992-93, investigates performance patterns, and forecasts the club's 2026-27 finish and next match.

The league forecast uses results only. The United analysis also includes shots, xG, player minutes, transfers and reported injury records where available. Read [the United findings](man_utd/man_utd_findings.md) for the written analysis and its cautions.

## Repository map

```text
src/
  league_forecast/   League models, simulation and synthetic demo
  man_utd/           Reusable United analysis and forecast code
tests/
  league_forecast/   Forecast model tests
  man_utd/           United analysis tests
notebooks/
  league_forecast/   Offline ML lesson
  man_utd/           Deep dive, season forecast and next-match notebooks
man_utd/
  data/              Season table and ignored provider-data caches
  images/            Saved chart exports
  man_utd_findings.md
```

The notebooks explain and visualize the work. The Python modules in `src/` hold the reusable
logic; `tests/` checks that logic separately.

## Setup and quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```bash
uv sync
uv run pytest -q
uv run python src/league_forecast/synthetic_demo.py
```

The demo uses fictional teams and scores. Its probabilities are not Premier League predictions. The first run of the real-data commands needs internet access to download public provider files.

## League forecast

### Run the real forecast

```bash
uv run python src/league_forecast/premier_league_predictor.py \
  --as-of YYYY-MM-DD --simulations 10000 --output champion_probabilities.csv
```

The forecast defaults to the hierarchical attack/defence model. `--as-of` is the last fully completed football date; it defaults to yesterday. The command downloads and validates completed results and the remaining fixture schedule, runs a rolling-origin backtest, simulates the rest of the season, and reports each club's title probability, expected points and finishing position. The CSV also includes top-four, top-half and relegation probabilities.

Useful options:

- `--model` selects another model; `--compare-models` runs the model comparison.
- `--first-season` and `--current-season` set the training range and target season.
- `--backtest-seasons`, `--origin-matchweeks` and `--backtest-simulations` control the rolling-origin backtest.
- `--output` writes the forecast table to a CSV file.

### Model comparison and limits

The hierarchical model is the default because it scored best overall in the rolling-origin evaluation across 2021/22–2025/26. It uses each club's season-specific attacking and defensive strengths, with partial pooling toward the prior season. Match forecasts are generated from Poisson goal models, and the remaining fixtures are simulated to produce final tables.

| Model | Match log loss | Match Brier | Title Brier | Probability given to actual champion |
| --- | ---: | ---: | ---: | ---: |
| Hierarchical (default) | **0.988** | **0.589** | **0.297** | **65%** |
| GLM, path simulation | 0.992 | 0.592 | 0.446 | 51% |
| Logistic | 0.992 | 0.592 | 0.463 | 55% |
| CatBoost | 0.998 | 0.596 | 0.477 | 53% |
| XGBoost | 1.000 | 0.596 | 0.462 | 55% |
| Table-only baseline | 1.067 | 0.645 | 0.643 | 35% |

These scores are backtest results, not guarantees. The title sample is only five champions, so title scores are noisy. Simulations reduce sampling noise but do not remove model or data uncertainty. The model does not know injuries, lineups, manager changes, cup and European matches, weather or betting odds. Results and fixtures come from public feeds that can contain spelling or scheduling differences, so check an important forecast against an official source.

The fully offline lesson is [`notebooks/league_forecast/ml_lesson.ipynb`](notebooks/league_forecast/ml_lesson.ipynb). It uses the synthetic demo data.

## Manchester United analysis

### Files and commands

- [Findings](man_utd/man_utd_findings.md): the historical record, xG and injury analysis, current-season forecast and limitations.
- [Deep dive notebook](notebooks/man_utd/deep_dive.ipynb): match statistics since 2000-01, shot-share robustness checks and optional xG, player-minute, transfer and injury analyses.
- [Season forecast notebook](notebooks/man_utd/season_forecast.ipynb): final-place and relegation simulations, required points and wins, what-if scenarios and backtests.
- [Next-match notebook](notebooks/man_utd/match_predictor.ipynb): United's match probabilities and comparison with bookmaker prices. In its backtest on 4,180 past matches, Bet365 was slightly better than this results-only model (log loss 0.960 vs. 0.973).

Run the season-record analysis:

```bash
uv run python src/man_utd/man_utd_analysis.py
```

Build the optional public enrichment files:

```bash
uv run python src/man_utd/performance_enrichment.py
```

Open the notebooks in VS Code or Jupyter, or start Jupyter Lab from the project root:

```bash
uv run jupyter lab notebooks
```

To execute the season forecast from a terminal and save its updated outputs:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/man_utd/season_forecast.ipynb
```

### Current season forecast

The saved forecast uses results through 22 December 2026. United had 11 points from 16 matches and were 20th. The main model forecasts about 40 final points, with 16th the most likely finish and a 21% relegation chance. Across five models, relegation chances range from 21% to 37%.

An 8th-place finish is possible but very unlikely in the main model: exactly 8th appears in about 0.4% of 10,000 simulations; a top-eight finish is about 0.6%. Those 8th-place runs have a median of 55 points (middle 80%: 53–57), requiring about 1.9–2.1 points per game from here. These are model outputs, not promises.

### Data coverage and cautions

- Season results cover 1992-93 through 2025-26. Match-level shots, shots on target and half-time scores begin in 2000-01; bookmaker odds are available from 2002-03.
- The current-season results come from [open-matchday](https://github.com/oladeeayo/open-matchday). Completed match data comes from [football-data.co.uk](https://www.football-data.co.uk/).
- Understat xG and player minutes, via the [xgtables archive](https://www.xgtables.io/understat-data/), cover completed seasons from 2017-18 through 2025-26. xG is provider-model dependent and is not comparable to the earlier shot-only history.
- Transfer fees are from a Transfermarkt-derived public file and stop at 2022-23, so United's more recent recruitment is not covered. Fees are incomplete nominal euro estimates; loans are excluded and totals are not adjusted for inflation.
- Injury histories are incomplete and reported days are lower-bound indicators. Dated overlapping spells for the same player are counted once. Reported missed-match totals can include other competitions and are not deduplicated to Premier League matches.
- The opponent top-six comparison is retrospective, based on final season positions. The shot-share bootstrap resamples seasons, not clubs. These analyses describe associations and benchmarks; they do not establish causes.

The downloaded provider data lives in `man_utd/data/cache/` and `man_utd/data/enrichment/`, which are excluded from git. The repository includes United's season table but does not include the downloaded match or enrichment files. Credit providers when publishing analysis based on their data.

## Testing

Run all tests offline:

```bash
uv run pytest -q
```

The United tests check the findings against the season and enrichment data when those files are available. If the files have not been built and a source is offline, the corresponding live-data checks skip; the twice-weekly live-data CI job requires the data and fails if source-backed numbers no longer match. The 22 December forecast figures are checked only where that day's saved download exists, because later downloads include newer results; CI skips them.

## Docker

Build the image and run the tests:

```bash
docker build -t premier-league-ml .
docker run --rm premier-league-ml
```

To save a real forecast CSV on the host:

```bash
mkdir -p output
docker run --rm -v "$PWD/output:/app/output" premier-league-ml \
  python src/league_forecast/premier_league_predictor.py --output output/champion_probabilities.csv
```

For Jupyter, mount volumes for downloaded United data so it persists between containers:

```bash
docker run --rm -p 127.0.0.1:8888:8888 \
  -v plml-cache:/app/man_utd/data/cache \
  -v plml-enrichment:/app/man_utd/data/enrichment \
  premier-league-ml jupyter lab --ip=0.0.0.0 --no-browser
```

The image includes code and locked packages, not provider data. To keep notebook edits made inside the container, mount the project folder at `/app` as well.

## CI/CD

GitHub Actions runs tests, then builds and tests the Docker image on pushes. The image is not published. A twice-weekly job (Mondays and Thursdays) downloads the live data, builds the United enrichment files, runs the United notebooks and checks the source-backed figures. The workflows are in `.github/workflows/`.

## Data use

Data copyright remains with its providers. This repository is for educational analysis, not gambling advice.
