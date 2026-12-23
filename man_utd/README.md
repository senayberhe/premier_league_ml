# Manchester United in the Premier League

A season-by-season look at Manchester United's Premier League record from 1992-93 to 2025-26, comparing Sir Alex Ferguson's era (through 2012-13) with the seasons since. The season forecast notebook builds on the league title forecast in [`league_forecast/`](../league_forecast/README.md); everything else here stands alone.

Read the write-up in [`man_utd_findings.md`](man_utd_findings.md). It also discusses the in-progress 2026-27 season separately.

For the deeper question of **why** United are falling and **how they could get back**, open the notebook [`man_utd_deep_dive.ipynb`](man_utd_deep_dive.ipynb). It uses every Premier League match since 2000-01 (about 10,000 games, with shots, shots on target, half-time scores and bookmaker odds) and has 17 charts. GitHub and VS Code show the saved charts without running anything.

To predict **where United will finish this season**, open [`man_utd_season_forecast.ipynb`](man_utd_season_forecast.ipynb). It simulates the rest of 2026-27 10,000 times with the league forecast's best model, works out the points and wins United need to stay up, compares five models and three what-ifs, and tests the model on 880 club forecasts from 11 past seasons. As of 22 December 2026 it gives United about 40 points, a most likely finish of 16th and a 21% chance of relegation. It gives an exact 8th-place finish about a 0.4% chance and a top-eight finish about 0.6%.

To predict **a single game**, open [`man_utd_match_predictor.ipynb`](man_utd_match_predictor.ipynb). It gives the chance of a win, draw or loss and of every scoreline in United's next game, shows how one result changes the next prediction, follows the model's game-by-game view of United, and compares the model with Bet365's odds on 4,180 games from 11 past seasons. As of 22 December 2026 it gives United a 46% chance of beating Nott'm Forest on 27 December (draw 25%, loss 30%); over the 11 seasons the bookmaker was a little better (log loss 0.960 against the model's 0.973).

## What's in this folder

```
man_utd/
├── README.md                  this guide
├── man_utd_findings.md        write-up of the season-table analysis
├── man_utd_deep_dive.ipynb    the match-level deep dive: why United fell, how they get back
├── man_utd_season_forecast.ipynb  where United will finish in 2026-27, and how sure we can be
├── man_utd_match_predictor.ipynb  United's next game, game-by-game updates, model vs bookmaker
├── analysis/                  the Python code
│   ├── man_utd_analysis.py        season table: checks, era comparison, trend chart
│   ├── match_analysis.py          match data: download, checks, per-club statistics
│   ├── performance_enrichment.py  xG, player minutes, transfers and injuries
│   ├── season_forecast.py         one club's chances from the league forecast's simulations
│   └── match_predictor.py         single-game predictions, walk-forward refits, odds comparison
├── tests/                     automated tests for each module (see Testing)
├── images/                    every chart as a PNG, redrawn by the script and the notebook
└── data/
    ├── man_utd_premier_league_seasons.csv   United's league record, 1992-93 to 2025-26
    ├── cache/                 downloaded provider files (not in git)
    └── enrichment/            built xG, minutes, transfer and injury files (not in git)
```

The notebook's charts are numbered in `images/` in the order they appear (`01_form_by_manager.png` to `17_injury_days_missed.png`), so you can use them without opening the notebook. The season forecast's charts are `forecast_01_history_of_low_starts.png` to `forecast_09_united_past_forecasts.png`, and the match predictor's `match_01_next_game_scores.png` to `match_05_model_vs_bookmaker.png`.

## Run it

From the project folder (see the [project README](../README.md) for installing with `uv`):

```bash
uv run python man_utd/analysis/man_utd_analysis.py
```

This prints the era comparison and the season record, and redraws `images/man_utd_trends.png`. The script finds the data and images folders from its own location, so it works from any folder.

To run the deep-dive notebook from the start, open it in VS Code or Jupyter and choose **Run All**, or from the project folder:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace man_utd/man_utd_deep_dive.ipynb
```

The first run downloads about 27 seasons of match files (a few MB) and takes a minute; later runs only re-download the current season, and fall back to the saved copy when offline.

The season forecast notebook runs the same way (`man_utd/man_utd_season_forecast.ipynb`) and takes about three minutes, most of it the 11-season backtest. It forecasts from the `AS_OF` date set in its first code cell (22 December 2026); change that date to update it. Its download is saved in `data/cache/forecast/` under that date, so re-running it doesn't download again.

The match predictor notebook (`man_utd/man_utd_match_predictor.ipynb`) uses the same download and takes about a minute, most of it refitting the model before every matchday of 11 seasons. To update it after a game, change its `AS_OF` date and run all cells.

## Headline numbers

| | Ferguson era, 1992-93 to 2012-13 | After Ferguson, 2013-14 to 2025-26 |
| --- | ---: | ---: |
| Seasons | 21 | 13 |
| Titles | 13 | 0 |
| Top-four finishes | 21 | 6 |
| Average finish | 1.5 | 5.4 |
| Points per 38 games | 82.2 | 66.3 |
| Goals scored per match | 2.01 | 1.59 |
| Goals conceded per match | 0.87 | 1.15 |

The first three seasons had 42 games, so the eras are compared per match, or as points over 38 games, rather than by raw totals. `tests/test_man_utd_analysis.py` checks that the figures quoted in the findings still match the data.

## About the data

[`data/man_utd_premier_league_seasons.csv`](data/man_utd_premier_league_seasons.csv) holds one row per completed season: finish, games played, wins, draws, losses, goals for and against, and points. It was transcribed from the [United season-by-season archive](https://www.unitedhistory.co.uk/manchester-united-season-stats.html) and cross-checked against it on 2026-12-18: all 34 seasons matched.

The script checks the CSV every time it loads and stops with an error that names the bad season if:

- a column or value is missing, a count is negative, or a number isn't whole;
- a season label isn't in the form `1999-00`, is repeated, or seasons are missing in between;
- games played don't match the league size (42 games up to 1994-95, 38 after);
- wins + draws + losses don't equal games played, or 3 × wins + draws doesn't equal points;
- a finish is outside the table (1–22 up to 1994-95, 1–20 after).

These checks catch typos that don't add up. A wrong number that still adds up can only be caught by comparing with the source again, so re-check new rows when you add a season.

**Adding a season:** once a season has finished, add its row to the CSV and run the script and the tests. The test that expects 34 seasons ending in 2025-26, and the era figures quoted in the findings, will then need updating on purpose. That is how the tests make sure the write-up never quietly falls out of date.

## Match data for the deep dive

- **Completed seasons, 2000-01 to 2025-26:** [football-data.co.uk](https://www.football-data.co.uk/englandm.php), one `E0.csv` per season. These include shots, shots on target, half-time scores, cards and, from 2002-03, Bet365 odds.
- **The current season:** [open-matchday](https://github.com/oladeeayo/open-matchday), which has the same match statistics but no odds.

The files belong to their providers, so they are cached in `data/cache/` and kept out of git. `manifest.json` records each cached file's source URL and SHA-256 hash; it records the download timestamp for files downloaded by this version. `match_analysis.py` checks that each completed season is a complete double round robin (all 380 directed home/away pairs, 38 appearances per club) and checks current data for duplicates and impossible totals.

**A measurement break the notebook checks:** from 2013-14 the feed shows a sharp fall in reported shots on target per club per match while goals stay fairly steady. Same-match shares are less exposed to a league-wide shift, but are not guaranteed unaffected if shot types are reclassified differently. The notebook now compares total-shot share with shots-on-target share, reports a season-cluster bootstrap interval, and tests the association on later completed seasons held out from fitting. These are robustness checks, not causal estimates; the bootstrap resamples seasons, not clubs.

For the opponent split, the notebook now groups matches by each opponent's finish in that season's top six rather than using a fixed historical "big six" list. This is an ex-post descriptive grouping, not a pre-match strength measure.

## Extra data: xG, squad continuity and transfers

All four inputs below are built from free public sources the first time the notebook runs (or with `uv run python man_utd/analysis/performance_enrichment.py`), in about a minute:

| File | Built from | Covers |
| --- | --- | --- |
| `xg_team_matches.csv` | [Understat](https://understat.com/) xG, via the [xgtables.io archive](https://www.xgtables.io/understat-data/) | completed seasons 2017-18 to 2025-26 |
| `player_appearances.csv` | the same archive: league minutes per player | 2017-18 to 2025-26 |
| `transfers.csv` | Transfermarkt fees collected by [ewenme/transfers](https://github.com/ewenme/transfers) | 2000-01 to 2022-23 (the collection stops there) |
| `injuries.csv` | Transfermarkt injury histories collected by [salimt/football-datasets](https://github.com/salimt/football-datasets) | 2017-18 to 2025-26 (built after the player minutes) |

Before anything is saved, each file is checked against the match data: every archived season must have 380 matches, every club name must match a club in that season, and the archive's 3,420 matches line up with the match data with identical scores. Raw downloads are cached in `data/cache/enrichment/`, and both folders are kept out of git because the data belongs to its providers. Credit Understat when publishing work built on the xG figures.

How the sources are converted: xG uses the figure Understat published for each match (falling back to the archive's own sum of shot xG). Player names carry Understat's player id so two players with the same name stay apart. Transfers leave out loans, loan fees and returns from loan; "free transfer" counts as a known fee of 0, and "-" or "?" as unknown. Academy players promoted to the first team appear as transfers in with no fee. The transfer source ends in 2022-23, leaving 2023-24 onward (including the current rebuild cycle) unobserved here. Fees are incomplete estimates in nominal euros, not inflation-adjusted costs; loans are excluded, so cross-era spending comparisons need price adjustment and fuller accounting data.

How injuries are matched to clubs: the injury file names Transfermarkt players but not their clubs. Each player's name is matched (ignoring accents and punctuation) to the club he played league minutes for that season in the Understat minutes. To keep namesakes apart, a name shared by several Transfermarkt players is used only when one of them is clearly the most valuable (at least €5m at his peak and five times the next); otherwise it is dropped. Players who changed club mid-season or never played a league minute that season are also left out, and a spell listed twice with different lengths keeps only the longest record. About 92% of Premier League player-seasons can be matched, so the totals are a **lower bound**. The summaries merge overlapping dated spells for each player before adding distinct days; `reported_spell_days` preserves the unmerged spell-duration sum for comparison. Transfermarkt's `matches_missed` can include all competitions and is still a sum of reports, so it is not deduplicated into Premier League match absences. Spot checks against widely reported injuries (Van Dijk's 2020 ACL, De Bruyne's 2023 hamstring, Rodri's 2024 ACL, Lisandro Martínez's 2025 ACL) match.

Existing files are kept on normal runs; use `refresh=True` in Python to rebuild source files. You can also replace an input with another provider's export using the documented columns:

The notebook can read provider exports from `data/enrichment/` when present. The files use normalized CSV schemas so xG models and reporting coverage remain explicit. In every file `season` is the start year (2024 for 2024-25), and club names are mapped to the match data's spelling (for example "Manchester United" becomes "Man United"). A total with nothing reported, such as a fee or missed days, stays empty rather than becoming 0:

- `xg_team_matches.csv`: `season,team,opponent,venue,match_date,home_goals,away_goals,xg_for,xg_against,source_model`; one row per club per match. The builder checks the exact date, home/away teams and score against the results feed. The [xgtables.io archive](https://www.xgtables.io/understat-data/) covers completed Premier League seasons from 2017-18; it has no 2026-27 file, and its current-season figures use a different model. xG is model-dependent and should not be spliced into the 2000-13 shot series as if definitions match.
- `injuries.csv`: `season,team,player,days_missed,matches_missed,source`; the built file also has `injury` and `from_date`. Days are merged into distinct calendar days per player when dates are available; raw spell-duration sums are retained in `reported_spell_days`. Injury histories are incomplete and inconsistently reported, so these totals are lower-bound indicators, not full availability.
- `transfers.csv`: `season,team,direction,fee_eur_m`; only known reported fees are numeric. A public [Transfermarkt-sourced historical transfer file](https://github.com/ewenme/transfers) exists from 1992-93, but its fee fields are incomplete and estimated; use fee coverage alongside totals.
- `player_appearances.csv`: `season,team,player,minutes`; use it to calculate adjacent-season minutes-share overlap as a squad-continuity measure. It is not the same as roster retention. A player-appearance export should include substitutes and be from one consistent provider.

`performance_enrichment.py` validates these inputs and produces xG per match, distinct reported injury days and raw spell days, known-fee totals, and adjacent-season minutes-share overlap. The notebook builds the files, charts United's xG and reported injury days against the league and the top four, and shows squad continuity, transfer and longest-injury tables.

**New season:** when 2026-27 finishes, change `CURRENT_SEASON` in `analysis/match_analysis.py` to 2027 and re-run the notebook.

## Testing

```bash
uv run pytest man_utd
```

The tests run offline and took about 40 seconds in the current environment; runtime varies with the forecast simulation checks.

- `tests/test_man_utd_analysis.py` runs on the real CSV. It checks loading and the 42-to-38 game scaling, the era split, and that the era figures quoted in `man_utd_findings.md` still match the data. It also checks that broken copies of the CSV are rejected, and that the chart is written.
- `tests/test_match_analysis.py` runs on small hand-made matches and a fake download. It checks name fixes, caching and the cache manifest, rows with extra fields, rejection of incomplete or impossible seasons, the download user agent, the per-club statistics, manager dates, opponent finishes, the league-relative rates, and the bootstrap and later-season holdout checks.
- `tests/test_season_forecast.py` checks the season forecast helpers on hand-made simulations and fixtures: points after a number of games, chances grouped by points or wins, the survival line, fixtures seen from one club's side, and the what-if rescaling of expected goals.
- `tests/test_match_predictor.py` checks the match predictor on a small made-up league: the score grid adds up to the win/draw/loss chances, walk-forward predictions never see their own or later results, ratings update between matchdays, odds are matched by club name with the margin removed, and the scores and betting check are right by hand. A real-data test rebuilds the next-game and season-so-far numbers quoted in the findings.
- `tests/test_notebooks.py` checks that no notebook has two identical code cells or duplicate cell ids, which is how an editor once overwrote the season forecast's main cell.
- `tests/test_performance_enrichment.py` checks the xG, transfer, injury and player-minutes builders and summaries: bad rows are rejected, xG fixtures match results by date/clubs/score, missing values never turn into zeros, provider club and player names are matched, namesakes are left out unless one clearly stands out, overlapping injury days are deduplicated per player, injuries go to the right club, and squad continuity only compares consecutive seasons.

## Sources

- Season records: <https://www.unitedhistory.co.uk/manchester-united-season-stats.html>
- Match data: <https://www.football-data.co.uk/> and <https://github.com/oladeeayo/open-matchday>
- xG and player minutes: Understat via <https://www.xgtables.io/understat-data/>
- Transfers: <https://github.com/ewenme/transfers>; injuries: <https://github.com/salimt/football-datasets> (both collected from Transfermarkt)
- Further sources for the write-up are listed at the end of [`man_utd_findings.md`](man_utd_findings.md).
