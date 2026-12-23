# Premier League analysis — Python & Machine Learning

An educational project in two parts, each in its own folder with its own README:

- **[`league_forecast/`](league_forecast/README.md):** Premier League title probabilities for all 20 clubs, from time-safe Elo and form features, goal models and Monte Carlo simulations of the rest of the season.
- **[`man_utd/`](man_utd/README.md):** why Manchester United have fallen since Ferguson and what would get them back, from season tables, match statistics, xG, injuries and transfers; and where they will finish this season, using the league forecast.

## What's in this repository

| Folder or file | What it is |
| --- | --- |
| `league_forecast/` | The title forecast: pipeline, offline demo, lesson notebook and tests, with its own [README](league_forecast/README.md). |
| `man_utd/` | The Manchester United analysis, with its own [README](man_utd/README.md): deep-dive notebook, findings, code, tests, charts and data. |
| `Dockerfile` | One image that runs the tests, the forecast, the Man Utd scripts or Jupyter (see [Docker](#docker)). |
| `.github/workflows/` | CI: tests and the Docker image on every push, the image published from `main`, and a nightly live-data check (see [CI/CD](#cicd)). |

## Quick start (Mac, Windows, Linux)

This project uses [uv](https://docs.astral.sh/uv/getting-started/installation/). Packages are listed in `pyproject.toml` and their exact versions are pinned in `uv.lock`.

```bash
uv sync                        # create .venv and install the exact locked versions
uv run pytest -q
uv run python league_forecast/synthetic_demo.py
```

For the other commands in this README, either put `uv run` in front of them as shown, or activate the environment first (`source .venv/bin/activate` on macOS / Linux, `.venv\Scripts\Activate.ps1` on Windows PowerShell).

The last line runs the forecast's offline demo on 20 fictional clubs; its probabilities **are not** real predictions.

### Sharing the project

Someone you share this with needs only [uv](https://docs.astral.sh/uv/getting-started/installation/) and an internet connection for the first run. `uv sync` installs the right Python (3.12) and the exact package versions, and every data file is downloaded and checked on first use: the match results, and for the Man Utd notebook the xG, player minutes, transfers and injuries. On a fresh copy with no data, all tests pass (the two that check figures quoted in `man_utd/man_utd_findings.md` are skipped until the Man Utd data is built), and the scripts and all three notebooks run without errors.

Share it through GitHub (add them as a collaborator on the private repository) or as a zip made from git, which contains only tracked files:

```bash
git archive --format=zip -o premier_league_ml.zip main
```

Do not zip the project folder itself. It also holds `.venv/` (hundreds of MB, and specific to your computer) and the downloaded provider data in `man_utd/data/cache/` and `man_utd/data/enrichment/`, which is kept out of git because it belongs to the providers.

To add a package, use `uv add <name>` (or `uv add --dev <name>` for development tools such as pytest) rather than editing `pyproject.toml` by hand.

## The two analyses

**League title forecast:** everything about it, including the real-data command, the model comparison and its limits, is in [`league_forecast/README.md`](league_forecast/README.md). With internet:

```bash
uv run python league_forecast/premier_league_predictor.py --simulations 10000
```

**Manchester United:** a season-by-season look comparing Ferguson's era (through 2012-13) with the seasons since, a deep-dive notebook on the causes, and a notebook forecasting where United finish in 2026-27. See [`man_utd/README.md`](man_utd/README.md). Quick start:

```bash
uv run python man_utd/analysis/man_utd_analysis.py
```

#### Where United will finish in 2026-27 (forecast as of 22 December 2026)

United were 20th with 11 points from 16 matches. [`man_utd/man_utd_season_forecast.ipynb`](man_utd/man_utd_season_forecast.ipynb) plays the remaining 22 matches 10,000 times with the league forecast's best model (the hierarchical attack/defence model):

| Outcome | Forecast |
| --- | ---: |
| Expected final points | 40 (90% of simulated seasons: 30 to 50) |
| Most likely finish | 16th |
| Relegated | 21% (21-37% across five models) |
| Top-half finish | 3% |
| Points that make United 90% safe | 38, or 8 wins from the last 22 |

- **History is gloomier than the model:** 27 of the 37 clubs with 11 points or fewer after 16 matches since 2000-01 were relegated. The model still credits United with the strength that took them to third last season.
- **It depends on which United is real:** at last season's chance quality (xG), relegation falls to about 1%; at this season's scoring and conceding rates, it rises to 73%.
- **How far to trust it:** on 880 club forecasts from 11 past seasons, the model beat a forecast that knows only the table, and its relegation chances came true about as often as they said. Its points ranges are too narrow, though, so the real range of outcomes is wider than the table shows.

**Single games:** [`man_utd/man_utd_match_predictor.ipynb`](man_utd/man_utd_match_predictor.ipynb) predicts United's next game (as of 22 December: 46% win, 25% draw, 30% loss against Nott'm Forest), updates after each result, and compares the model with Bet365's odds on 4,180 games from 11 past seasons. The bookmaker is a little better (log loss 0.960 against 0.973), and the model cannot beat the odds, as expected for a model that sees only results.

The full write-up, with the cautions, is in [`man_utd/man_utd_findings.md`](man_utd/man_utd_findings.md#where-united-will-finish-in-2026-27-the-forecast). The model sees only results, not injuries, manager changes or January signings; this is educational analysis, not betting advice.

### Adding another club

To study another club, give it its own folder next to `man_utd/` (for example `arsenal/`) with the same layout: `analysis/`, `tests/`, `images/`, `data/`, a README and a notebook. Two things can be reused rather than rebuilt:

- `league_forecast/` already covers all 20 clubs: its output lists every club's title probability, expected points and finishing position.
- `man_utd/analysis/match_analysis.py` downloads and checks every Premier League match since 2000-01 for all clubs. The United-specific parts are the `UNITED` name, the `MANAGERS` dates and the helpers built on them (`manager_on`, `united_matches`, `manager_table`); the rest works for any club.

## Testing

```bash
uv run pytest -q
```

All tests run offline, in about 20 seconds.

- `league_forecast/test_predictor.py` checks the forecast; see [`league_forecast/README.md`](league_forecast/README.md#testing).
- `man_utd/tests/` holds the Manchester United tests; see [`man_utd/README.md`](man_utd/README.md#testing).

The real downloads and data sources are checked once a day by the nightly CI job, not by these tests.

## Docker

The image holds the exact locked packages and the code, but no downloaded data: that goes into named volumes, so it survives between runs and is never inside an image you share. Start Docker Desktop, then from the project folder:

```bash
docker build -t premier-league-ml .

# The tests (the default command)
docker run --rm premier-league-ml

# The real title forecast; the CSV appears in ./output on your computer
mkdir -p output   # create it yourself, so it belongs to you and not to Docker
docker run --rm -v "$PWD/output:/app/output" premier-league-ml \
  python league_forecast/premier_league_predictor.py --output output/champion_probabilities.csv

# Build the Man Utd data (xG, minutes, transfers, injuries) into volumes
docker run --rm -v plml-cache:/app/man_utd/data/cache -v plml-enrichment:/app/man_utd/data/enrichment \
  premier-league-ml sh -c "cd man_utd && python analysis/performance_enrichment.py"

# Jupyter for the notebooks: open the http://127.0.0.1:8888/lab?token=... link it prints
docker run --rm -p 127.0.0.1:8888:8888 \
  -v plml-cache:/app/man_utd/data/cache -v plml-enrichment:/app/man_utd/data/enrichment \
  premier-league-ml jupyter lab --ip=0.0.0.0 --no-browser
```

Jupyter asks for the token in that link, and `127.0.0.1` keeps it reachable from your own computer only. Changes you make to notebooks inside the container are lost when it stops; to keep them, add `-v "$PWD:/app"` so the container works on your project folder directly. The image is about 1.9 GB, mostly CatBoost, XGBoost, SciPy and Jupyter, and the first build takes several minutes.

To use the image CI publishes instead of building your own, log in once with a GitHub token that has the `read:packages` scope (`docker login ghcr.io -u <your GitHub username>`), then `docker pull ghcr.io/senayberhe/premier_league_ml:latest` and use that name in place of `premier-league-ml`. It is private, like the repository.

## CI/CD

GitHub Actions runs two workflows (in `.github/workflows/`):

- **CI, on every push to any branch:** the tests with `uv`, then the Docker image is built and the tests run inside it with networking switched off, which proves they need no internet. It also checks that no downloaded provider data is in the image. On `main`, once all of that passes, the image is published to `ghcr.io/senayberhe/premier_league_ml` with the tags `latest` and the commit (`sha-…`), for both Intel and Apple Silicon.
- **Nightly live-data check, 05:17 UTC:** downloads all data from scratch, builds the four Man Utd files, runs both Man Utd notebooks and the real forecast, then runs every test with `REQUIRE_LIVE_DATA=1`, so the checks of the figures quoted in `man_utd/man_utd_findings.md` fail instead of skipping when data is missing. A broken source or an out-of-date number shows up here within a day. It can also be started by hand from the repository's **Actions** tab.

Each action is pinned to an exact commit, so a moved tag can't change what runs. On a private repository these jobs use GitHub Actions minutes from your plan; expect a few minutes per push (more when the image is published from `main`) and a few minutes per night.

## Data

Data copyright remains with its providers. This repository does not include downloaded match data; the code downloads it when it runs. The only data file included is the Manchester United season table in `man_utd/data/`. Each folder's README lists its sources. This project is intended for educational analysis, not gambling advice.
