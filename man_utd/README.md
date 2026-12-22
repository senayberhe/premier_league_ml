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
| `test_match_analysis.py` | Offline tests for `match_analysis.py`. |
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

The files belong to their providers, so they are cached in `data/cache/` and kept out of git. `match_analysis.py` checks that every completed season has 380 matches between 20 clubs, with each pair meeting home and away, and stops with an error otherwise.

**A trap the notebook explains:** from 2013-14 the data counts shots on target more strictly (about 7 per club per match before, about 4.5 after, while goals stay flat). Shares such as "United's share of the shots on target" are unaffected, but conversion, save rate and PDO are only compared with the league average of the same season.

**New season:** when 2026-27 finishes, change `CURRENT_SEASON` in `match_analysis.py` to 2027 and re-run the notebook.

## Testing

```bash
uv run pytest man_utd
```

The tests run offline in about two seconds.

- `test_man_utd_analysis.py` runs on the real CSV. It checks loading and the 42-to-38 game scaling, the era split, and that the era figures quoted in `man_utd_findings.md` still match the data. It also checks that broken copies of the CSV are rejected, and that the chart is written.
- `test_match_analysis.py` runs on small hand-made matches and a fake download. It checks name fixes, caching, rows with extra fields, rejection of incomplete seasons, the per-club statistics, manager dates, and the league-relative rates.

## Sources

- Season records: <https://www.unitedhistory.co.uk/manchester-united-season-stats.html>
- Match data: <https://www.football-data.co.uk/> and <https://github.com/oladeeayo/open-matchday>
- Further sources for the write-up are listed at the end of [`man_utd_findings.md`](man_utd_findings.md).
