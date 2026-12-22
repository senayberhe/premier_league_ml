# Manchester United in the Premier League

A season-by-season look at Manchester United's Premier League record from 1992-93 to 2025-26, comparing Sir Alex Ferguson's era (through 2012-13) with the seasons since. It is separate from the title forecast in the [project README](../README.md) and doesn't use any of its code.

Read the write-up in [`man_utd_findings.md`](man_utd_findings.md). It also discusses the in-progress 2026-27 season separately.

For the deeper question of **why** United are falling and **how they could get back**, open the notebook [`man_utd_deep_dive.ipynb`](man_utd_deep_dive.ipynb). It uses every Premier League match since 2000-01 (about 10,000 games, with shots, shots on target, half-time scores and bookmaker odds) and has 15 charts. GitHub and VS Code show the saved charts without running anything.

## What's in this folder

| File | What it is |
| --- | --- |
| `man_utd_analysis.py` | Loads and checks the season table, compares the two eras, and draws the trend chart. |
| `data/man_utd_premier_league_seasons.csv` | United's league record, one row per completed season, 1992-93 to 2025-26. |
| `man_utd_findings.md` | Write-up of what the numbers show. |
| `man_utd_trends.png` | Points per 38 games, goals per match and league finish by season. The script redraws it. |
| `test_man_utd_analysis.py` | Automated tests (see [Testing](#testing)). |
| `man_utd_deep_dive.ipynb` | The match-level deep dive: why United fell and what it would take to get back. |
| `match_analysis.py` | Downloads, checks and summarises the match data the notebook uses. |
| `performance_enrichment.py` | Validates and summarizes optional xG, injury, transfer, and player-minutes CSV inputs. |
| `test_match_analysis.py` | Offline tests for `match_analysis.py`. |
| `test_performance_enrichment.py` | Offline tests for `performance_enrichment.py`. |
| `data/cache/` | The downloaded match files. Created on first run and not committed (see [Match data](#match-data-for-the-deep-dive)). |

## Run it

From the project folder (see the [project README](../README.md) for installing with `uv`):

```bash
uv run python man_utd/man_utd_analysis.py
```

This prints the era comparison and the season record, and redraws `man_utd_trends.png`. The script finds its data and chart next to itself, so it works from any folder.

To run the deep-dive notebook from the start, open it in VS Code or Jupyter and choose **Run All**, or from the project folder:

```bash
uv run jupyter nbconvert --to notebook --execute --inplace man_utd/man_utd_deep_dive.ipynb
```

The first run downloads about 27 seasons of match files (a few MB) and takes a minute; later runs only re-download the current season, and fall back to the saved copy when offline.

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

The first three seasons had 42 games, so the eras are compared per match, or as points over 38 games, rather than by raw totals. `test_man_utd_analysis.py` checks that the figures quoted in the findings still match the data.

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

Three of the four inputs below are built from free public sources the first time the notebook runs (or with `uv run python man_utd/performance_enrichment.py`), in about 30 seconds:

| File | Built from | Covers |
| --- | --- | --- |
| `xg_team_matches.csv` | [Understat](https://understat.com/) xG, via the [xgtables.io archive](https://www.xgtables.io/understat-data/) | completed seasons 2017-18 to 2025-26 |
| `player_appearances.csv` | the same archive: league minutes per player | 2017-18 to 2025-26 |
| `transfers.csv` | Transfermarkt fees collected by [ewenme/transfers](https://github.com/ewenme/transfers) | 2000-01 to 2022-23 (the collection stops there) |
| `injuries.csv` | not built: no free source has consistent coverage | — |

Before anything is saved, each file is checked against the match data: every archived season must have 380 matches, every club name must match a club in that season, and the archive's 3,420 matches line up with the match data with identical scores. Raw downloads are cached in `data/cache/enrichment/`, and both folders are kept out of git because the data belongs to its providers. Credit Understat when publishing work built on the xG figures.

How the sources are converted: xG uses the figure Understat published for each match (falling back to the archive's own sum of shot xG). Player names carry Understat's player id so two players with the same name stay apart. Transfers leave out loans, loan fees and returns from loan; "free transfer" counts as a known fee of 0, and "-" or "?" as unknown. Academy players promoted to the first team appear as transfers in with no fee.

Existing files are never overwritten, so you can replace any of them with another provider's export in the same columns:

The notebook can read provider exports from `data/enrichment/` when present. The files use normalized CSV schemas so xG models and reporting coverage remain explicit. In every file `season` is the start year (2024 for 2024-25), and club names are mapped to the match data's spelling (for example "Manchester United" becomes "Man United"). A total with nothing reported, such as a fee or missed days, stays empty rather than becoming 0:

- `xg_team_matches.csv`: `season,team,match_date,xg_for,xg_against,source_model`; one row per club per match. The [xgtables.io archive](https://www.xgtables.io/understat-data/) covers completed Premier League seasons from 2017-18; it has no 2026-27 file, and its current-season figures use a different model. xG is model-dependent and should not be spliced into the 2000-13 shot series as if definitions match.
- `injuries.csv`: `season,team,player,days_missed,matches_missed,source`; only explicitly reported absence totals. Injury histories are incomplete and inconsistently reported, so these totals are lower-bound indicators, not full availability.
- `transfers.csv`: `season,team,direction,fee_eur_m`; only known reported fees are numeric. A public [Transfermarkt-sourced historical transfer file](https://github.com/ewenme/transfers) exists from 1992-93, but its fee fields are incomplete and estimated; use fee coverage alongside totals.
- `player_appearances.csv`: `season,team,player,minutes`; use it to calculate adjacent-season minutes-share overlap as a squad-continuity measure. It is not the same as roster retention. A player-appearance export should include substitutes and be from one consistent provider.

`performance_enrichment.py` validates these inputs and produces xG per match, reported missed time, known-fee totals, and adjacent-season minutes-share overlap. The notebook builds what it can, then charts United's xG against the top four and shows squad continuity and transfer tables. Injuries stay out until a provider export is added; the notebook says so rather than inventing values.

**New season:** when 2026-27 finishes, change `CURRENT_SEASON` in `match_analysis.py` to 2027 and re-run the notebook.

## Testing

```bash
uv run pytest man_utd
```

The tests run offline in about two seconds.

- `test_man_utd_analysis.py` runs on the real CSV. It checks loading and the 42-to-38 game scaling, the era split, and that the era figures quoted in `man_utd_findings.md` still match the data. It also checks that broken copies of the CSV are rejected, and that the chart is written.
- `test_match_analysis.py` runs on small hand-made matches and a fake download. It checks name fixes, caching and the cache manifest, rows with extra fields, rejection of incomplete or impossible seasons, the per-club statistics, manager dates, opponent finishes, the league-relative rates, and the bootstrap and later-season holdout checks.
- `test_performance_enrichment.py` checks the optional xG, transfer, injury and player-minutes summaries: bad rows are rejected, missing values never turn into zeros, provider club names are matched, and squad continuity only compares consecutive seasons.

## Sources

- Season records: <https://www.unitedhistory.co.uk/manchester-united-season-stats.html>
- Match data: <https://www.football-data.co.uk/> and <https://github.com/oladeeayo/open-matchday>
- Optional xG and transfer input references: <https://www.xgtables.io/understat-data/> and <https://github.com/ewenme/transfers>
- Further sources for the write-up are listed at the end of [`man_utd_findings.md`](man_utd_findings.md).
