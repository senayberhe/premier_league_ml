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
| `man_utd/` | The Manchester United analysis, kept separate from the forecast: |
| `man_utd/man_utd_analysis.py` | Era comparison and trend chart. |
| `man_utd/data/man_utd_premier_league_seasons.csv` | United's league record, 1992-93 to 2025-26. |
| `man_utd/man_utd_findings.md` | Write-up of the analysis. |
| `man_utd/man_utd_trends.png` | The trend chart the script draws. |
| `man_utd/test_man_utd_analysis.py` | Its automated tests. |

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
- It forecasts with the **hierarchical model** by default: per-season attack and defence strengths for every club, with partial pooling (see Key terms). `--model` picks another model; see [Which model?](#which-model) below.
- Before forecasting, it runs a **rolling-origin backtest** on the last 5 completed seasons (change with `--backtest-seasons`). Each past season is forecast from several points in it: matchweeks 0, 10, 20 and 30 by default (change with `--origin-matchweeks 5 15 25`, or give the flag with no numbers to skip it). Each forecast uses only the results known at that point, exactly like a live forecast. It scores the remaining-match predictions (Brier, log loss, calibration table) and the **title** forecast against the real champion, next to a naive baseline that knows the table but nothing about the teams. Each forecast runs `--backtest-simulations` seasons (default 2000).
- With an Elo-and-form model (`--model glm` or a classifier) it also runs the **season backtest**: each season predicted by a model trained only on earlier seasons, with Elo and form updating as the season goes. The hierarchical model has no Elo or form, so this step is skipped for it.
- `--compare-models` also runs every model through the same rolling-origin backtest and prints one table (a few minutes).
- It reports probabilities, average final points, finish position, and five next-fixture 1X2 forecasts; it exports a CSV.
- A valid, complete 380-fixture schedule with precisely 20 clubs is required. If sources are unavailable or inconsistent, the script stops with an error instead of inventing matches.
- It lists clubs that have no earlier seasons in the data; normally these are only promoted clubs. If more than 3 are listed, it warns: a club is probably spelled differently in the two sources, so add the missing spelling to `TEAM_ALIASES` in `premier_league_predictor.py`.

### Which model?

Every model was run through the same rolling-origin backtest on 2021/22–2025/26 (5 seasons × 4 origins, averaged over 3 random seeds). Settings were tuned only on the earlier validation seasons 2016/17–2020/21, so this is a fair out-of-sample test. Lower is better, except P(champion), the average probability given to the real champion.

| Model (`--model`) | Match log loss | Match Brier | Calibration error | Title Brier | P(champion) |
| --- | --- | --- | --- | --- | --- |
| `hierarchical` (default) | **0.988** | **0.589** | 0.020 | **0.297** | **65%** |
| `glm`, path simulation | 0.992 | 0.592 | 0.012 | 0.446 | 51% |
| `logistic` | 0.992 | 0.592 | 0.014 | 0.463 | 55% |
| `glm --fixed-ratings` | 0.992 | 0.592 | 0.009 | 0.460 | 54% |
| `catboost` | 0.998 | 0.596 | 0.019 | 0.477 | 53% |
| `xgboost` | 1.000 | 0.596 | 0.019 | 0.462 | 55% |
| naive baseline | 1.067 | 0.645 | 0.010 | 0.643 | 35% |

- **Hierarchical** is best on match and title scores, so it is the default. It also won on the validation seasons (log loss 0.960 vs 0.972). Its calibration error is a little higher: its probabilities are sharper, and slightly too sharp in places. Three of the five test champions were Manchester City, which suits a model that carries strength from season to season, so treat the size of the title gap with care. Title Brier varied by under 0.01 between seeds, so the gap is not simulation noise.
- **Classifiers** (`logistic`, `xgboost`, `catboost`) predict home/draw/away directly from the GLM's features. Each simulated match draws its result from the classifier and a scoreline with that result from the Poisson model, so the tiebreakers still see realistic goals. None beat the Poisson GLM. The simplest settings tuned best (2-level trees for XGBoost, 3 for CatBoost): with a few thousand matches and noisy features, flexible models mostly fit noise.
- Options for the `glm` model, each tested the same way:
  - **Path-dependent simulation** (on by default for `glm`): inside each simulated season, Elo and form update after every simulated match in date order. It beat `--fixed-ratings` on title Brier at matchweeks 10–30 (0.441–0.451 vs 0.457–0.462 overall) but was worse pre-season. It takes about 40% longer.
  - `--features` adds `rest` (days since each club's last league match), `shots` (last-five shots-on-target form, a stand-in for xG, which the free sources don't provide) or `all`. On the validation seasons `shots` helped slightly (log loss 0.963 vs 0.966); rest days did not. On the test seasons `shots` gave slightly better match forecasts but no better title forecasts, so it is opt-in. It warns if this season's results are missing shot data.
  - `--half-life-days` down-weights older training matches. Every half-life tried (365–1460 days) made validation scores worse.
  - `--dixon-coles` adds the Dixon–Coles low-score correction (see Key terms). The fitted ρ was only −0.03, match scores were unchanged and title Brier slightly worse (0.467 vs 0.460), so it is off. It works with the hierarchical model too.
## Guided notebook

Open `Premier_League_ML_Lesson.ipynb` in VS Code and pick the project's `.venv` as the kernel, or run `uv run jupyter lab`. It follows: league rules → goal probabilities → leakage-safe features → holdout evaluation → 10,000 simulated seasons → chart → exercises. It runs fully offline.

## Manchester United historical analysis

A season-by-season look at Manchester United in the Premier League, comparing Ferguson's era (through 2012-13) with the seasons since. Everything for it lives in the [`man_utd/`](man_utd/) folder. Read the findings in [`man_utd/man_utd_findings.md`](man_utd/man_utd_findings.md), which also discusses the in-progress 2026/27 season separately.

```bash
uv run python man_utd/man_utd_analysis.py
```

This prints the era comparison and the season record, and regenerates `man_utd/man_utd_trends.png`.

**About the data.** [`man_utd/data/man_utd_premier_league_seasons.csv`](man_utd/data/man_utd_premier_league_seasons.csv) holds one row per completed season (finish, games played, wins, draws, losses, goals, points). It was transcribed from the [United season-by-season archive](https://www.unitedhistory.co.uk/manchester-united-season-stats.html) and cross-checked against it on 2026-12-18: all 34 seasons matched.

The script checks the CSV every time it loads and stops with an error that names the bad season if:

- a column or value is missing, a count is negative, or a number isn't whole;
- a season label isn't in the form `1999-00`, is repeated, or seasons are missing in between;
- games played don't match the league size (42 games up to 1994-95, 38 after);
- wins + draws + losses don't equal games played, or 3 × wins + draws doesn't equal points;
- a finish is outside the table (1–22 up to 1994-95, 1–20 after).

These checks catch typos that don't add up. A wrong number that still adds up can only be caught by comparing with the source again, so re-check new rows when you add a season.

## Testing

```bash
uv run pytest -q
```

All tests run offline, in about 20 seconds.

- `test_predictor.py` checks the match probabilities, points table, schedule handling, the absence of look-ahead in features, goal-model training, the season simulation (fixed, path-dependent and classifier-driven), tiebreakers and point deductions, every model (Dixon–Coles, hierarchical, logistic, XGBoost, CatBoost), the extra features, and both backtests (including that every model trains only on results up to its cutoff), using synthetic data.
- `man_utd/test_man_utd_analysis.py` runs on the real United CSV. It checks loading and the 42-to-38 game scaling, the era split, and that the era figures quoted in `man_utd/man_utd_findings.md` still match the data. It also checks that broken copies of the CSV are rejected, and that the chart is written.

The real-data forecast is tested end to end with the download replaced by synthetic data. The download itself, and the live data sources, are not tested.

## Key terms

- **Target:** full-time home and away goals (`FTHG`, `FTAG`).
- **Features:** pre-match strength (Elo) and last-five match form. Never use final score, post-match shots, or final standings to predict a prior kickoff.
- **Poisson GLM:** `log(expected_goals) = beta0 + beta1*x1 + ...`; predicts nonnegative mean goal rate per team.
- **Dixon–Coles correction:** real matches end 0–0 and 1–1 a little more often than two independent Poisson counts predict. One extra parameter, ρ, reweights just the 0–0, 1–0, 0–1 and 1–1 scorelines; it is fitted by maximum likelihood on the training matches. Negative ρ means more low-scoring draws.
- **Skellam:** difference of two independent Poisson counts; converts expected goals to home/draw/away probabilities.
- **Path-dependent simulation:** the ratings inside each simulated season react to that season's simulated results, instead of staying frozen at today's values.
- **Monte Carlo:** repeatedly samples all remaining results and recalculates points, goal difference, goals scored, champion.
- **Out-of-sample evaluation:** model sees only earlier seasons; evaluation uses a later, completely held-out season.
- **Rolling backtest:** repeat the out-of-sample evaluation for several seasons in turn (train on everything before 2021/22, test on 2021/22; then train up to 2021/22, test on 2022/23; and so on). One lucky season can mislead; several cannot easily.
- **Rolling-origin backtest:** pretend it is matchweek 10 (or 0, 20, 30) of a past season, forecast the rest of that season using only what was known then, and score it against what really happened. Repeat for several origins and seasons. Matchweek *m* means the day on which the season's (10·*m*)-th match was played, since the data has no matchweek column; matchweek 0 is the day before the season starts.
- **Calibration:** whether forecast probabilities match how often things really happen. If the model says "40% home win" for 500 matches, about 200 of them should be home wins. The calibration table groups forecasts into bins (0.3–0.4, 0.4–0.5, …) and compares the average forecast with the observed share. **Calibration error** is the average size of that gap; a model that always predicts league averages can score well on it while knowing nothing, so read it next to Brier and log loss.
- **Head-to-head tiebreak:** when clubs finish level on points, goal difference and goals scored, a mini-table of only the matches between them decides; away goals in those matches come next.
- **Title Brier:** sum over the 20 clubs of (title probability − 1 if champion, else 0)². 0 is a perfect forecast; giving every club 1/20 scores 0.95.
- **Hierarchical attack/defence model:** `log(home goals) = base + home advantage + home attack − away defence`, and the same without home advantage for away goals. Each club gets its own attack and defence for each season. The *prior* says a club's strength this season is close to last season's, and a promoted club's strength is close to the *average promoted club*, which is learned from every promoted club in the data. That sharing is **partial pooling**: clubs with little data borrow information from similar clubs. The most probable values (MAP) are found with scipy's L-BFGS.
- **Time decay:** a training match `h` days older than the newest one gets weight `0.5 ** (h / half_life)`, so recent seasons count more.
- **Validation vs. test seasons:** settings are chosen on seasons the backtest never scores. Choosing them on the backtest seasons themselves would make the backtest look better than the model really is.
- **Brier skill:** `1 - model Brier / baseline Brier`, the share of the baseline's error the model removes. Above 0 means better than the baseline.
- **Brier score:** average sum of squared prediction errors across home/draw/away, smaller is better.
- **Log loss:** penalizes confident wrong predictions strongly; smaller is better.

## Limits you should know before making claims

1. Results and fixture data come from separate community/public providers with possible spelling, rescheduling or data-quality differences; check against an official source.
2. Goal totals are treated as *conditionally independent* Poisson variables (optionally with the Dixon–Coles low-score correction). This does not capture all game-state dependence or extra-Poisson variation. Draws are never forecast above about 30%, which the calibration table shows.
3. Elo and form update after each simulated match, but the **goal models are not refitted** inside a simulated season, and the update rules (Elo K-factor 24, five-match form) were chosen by hand rather than tuned. Path-dependent simulation spreads outcomes wider; pre-season that made the favourite look less certain than it turned out to be in 2021/22–2025/26.
4. In the default model, newly promoted clubs start at an average Elo, which is crude. The hierarchical model learns a promoted-club average instead, but historical Premier League data alone still cannot tell good promoted clubs from bad ones before they play. Championship, transfer or player data would help.
5. It does not include injuries, lineups, European or cup games, manager changes, weather, or market odds. No free source here has injuries known at kickoff, and only 3% of this season's matches have xG, so neither is used. Rest days count league matches only, which may be why they didn't help. In path-dependent simulation, shot form stays at its value on the forecast date, because simulated matches have no shots.
6. Ties follow Premier League Rule C.17: points, goal difference, goals scored, then head-to-head points and head-to-head away goals among the clubs still level; a play-off is replaced by a random pick. If head-to-head separates only some of three or more tied clubs, the rule is not re-applied to the rest. On real data, head-to-head changed the simulated champion in under 0.01% of backtest seasons.
   Point deductions are listed by hand, with their announcement dates, in `POINT_DEDUCTIONS` (so far only 2023/24: Everton −8, Nottingham Forest −4). Add new ones there, using the club spelling from the data; a misspelled club stops the run with an error.
7. The rolling-origin backtest scores **title** forecasts, but with the default 5 seasons that is only 5 champions, so the title scores are noisy. Treat them as a sanity check, not proof; the model comparison leans on the match scores (thousands of matches) as much as on the title scores.
8. Simulation sampling uncertainty is not the same as model uncertainty. 10,000 runs reduce Monte Carlo noise but do not eliminate parameter bias or data uncertainty.
9. `--as-of` is **end-of-day** and historical results may be corrected later by the provider. For strict historical reproducibility, use date-stamped or pinned provider snapshots.

## Source references

- Historical results CSVs: <https://www.football-data.co.uk/englandm.php> and `https://www.football-data.co.uk/mmz4281/2526/E0.csv` (2025/26 example).
- Current-season results and upcoming fixtures: <https://github.com/oladeeayo/open-matchday> (2026/27 paths `results_2627.csv` and `fixtures_2627.csv`; consult source terms for reuse).
- League rules and tiebreakers: <https://www.premierleague.com/en/news/58905>
- Manchester United season records: <https://www.unitedhistory.co.uk/manchester-united-season-stats.html>

Data copyright remains with its providers. This repository does not include the football-data.co.uk or open-matchday CSVs; the forecast downloads them when it runs. The only data file included is the Manchester United season table described above, in `man_utd/data/`. This project is intended for educational analysis, not gambling advice.
