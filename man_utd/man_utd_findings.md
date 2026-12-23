# Why Manchester United are losing: a Premier League data review

## Scope

This first pass uses final league tables from 1992-93 through 2025-26 (34 completed seasons). It compares Ferguson's final 21 Premier League seasons, ending in 2012-13, with the 13 completed seasons after him. The three opening seasons had 42 matches; all later seasons had 38. Era comparisons therefore use points per match and the equivalent points over 38 matches, rather than raw points alone.

The current 2026-27 season is shown separately as an in-progress snapshot: as of 22 December (latest league results through 21 December), United had 11 points from 16 matches (2 wins, 5 draws, 9 losses), in 20th place. That short sample is not mixed into full-season averages.

## What the numbers say

| Measure | Ferguson era, 1992-93 to 2012-13 | After Ferguson, 2013-14 to 2025-26 |
| --- | ---: | ---: |
| Completed seasons | 21 | 13 |
| Premier League titles | 13 | 0 |
| Top-four finishes | 21 | 6 |
| Average finish | 1.52 | 5.38 |
| Points per match | 2.163 | 1.745 |
| Points per 38 matches | 82.2 | 66.3 |
| Goals scored per match | 2.009 | 1.591 |
| Goals conceded per match | 0.868 | 1.150 |

The post-Ferguson points rate is about 19% lower. Scoring fell about 21% per match while goals conceded rose about 33%. The outcome data therefore shows a two-sided performance decline; it does not by itself identify the causes.

The clearest break is immediate: United went from 89 points and first place in 2012-13 to 64 points and seventh in 2013-14. The 25-point fall equals 0.66 points per match. The club later produced strong seasons—81 points and second in 2017-18, 74 points and second in 2020-21, 75 points and third in 2022-23, then 71 points and third in 2025-26—but did not sustain that level into a title challenge. This rebound-and-drop pattern points to volatility as well as a lower average.

The recent extremes make the volatility plain. In 2024-25 United finished 15th with 42 points and 18 defeats, the club's most Premier League losses in a season. In 2025-26 they recovered to third with 71 points. In the 2026-27 snapshot, they had only 11 points from 16 matches. One good season can lift the average, but it does not yet show a stable return to the old standard.

## What may explain it

### 1. The club lost a durable football operating model

The results break sharply at the Ferguson handover, and the next 13 seasons contain repeated peaks and troughs rather than a continuous title-level run. The club has also changed its senior football leadership and head coaches repeatedly. Its 2025 annual filing described new appointments for the CEO, football director, and head coach; a later filing recorded another head-coach departure and an interim appointment during 2025-26. This supports a continuity problem as a serious hypothesis: recruitment, coaching, and squad construction may not have followed one stable plan. The season table alone cannot prove that was the cause.

### 2. Recruitment spending has not reliably become team performance

United have continued to invest in the first-team squad. The 2025 annual filing reported £196.4m in player-registration amortization and £537.3m in unamortized registration value. Those accounting measures are not the same as transfer spend or net spend, and they do not tell us which signings succeeded. They do show why “we simply did not spend” is too simple. The key question is whether the club bought the right profiles, at the right time, and kept enough of a coherent core together.

### 3. Both attack and defence lost ground

Across the two eras, goals scored per match fell from 2.01 to 1.59, and goals conceded rose from 0.87 to 1.15. In 2024-25, the attack scored only 44 goals in 38 matches; in 2023-24 United conceded 58. Those outcomes are consistent with problems in chance creation, finishing, defensive structure, and availability, but goals alone cannot separate those mechanisms. We need shots, expected goals, field position, pressing, and player availability to say which mattered most.

### 4. The league's bar rose, but that is not the whole explanation

Competition from other clubs affects finishing position, so rank by itself can exaggerate or soften a decline. Points per match and goal rates help correct for different season lengths and show that United's own output fell too. A proper next step is to compare United against title contenders and the rest of the league season by season, to estimate how much of the gap came from United weakening and how much came from rivals improving.

### 5. Ownership and finances are context, not a proven single cause

The 2005 leveraged takeover and later changes in football control are part of the club's institutional history. But blaming ownership alone would go beyond this performance dataset. To test that claim, we need year-by-year debt and interest, football operating investment, wage spending, transfer spending and sales, and comparable data for rival clubs. The available evidence shows a governance context and substantial squad accounting costs; it does not establish a one-variable explanation.

## Injuries, 2017-18 to 2025-26

The enrichment step now builds a reported injury history for every Premier League club from Transfermarkt records (see the README for how players are matched to clubs). For each club-season it adds up the days that league players were recorded as injured. About 8% of player-seasons cannot be matched safely, so every total is a lower bound, and a spell counts in full in the season it started.

| Season | United days missed | League median | Top-four average | United's rank (1 = most) | United finish |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2017-18 | 1,206 | 868 | 998 | 5 | 2nd |
| 2018-19 | 1,567 | 1,162 | 1,254 | 5 | 6th |
| 2019-20 | 1,903 | 1,236 | 1,302 | 2 | 3rd |
| 2020-21 | 1,252 | 972 | 1,027 | 5 | 2nd |
| 2021-22 | 889 | 866 | 832 | 10 | 6th |
| 2022-23 | 1,082 | 941 | 948 | 8 | 3rd |
| 2023-24 | 1,929 | 1,387 | 1,154 | 5 | 8th |
| 2024-25 | 1,626 | 1,322 | 1,217 | 5 | 15th |
| 2025-26 | 1,029 | 1,002 | 955 | 8 | 3rd |

What it shows:

- **United lost more reported days than both the league median and the top-four average in all nine seasons.** Over the nine seasons that is 12,483 days, against about 9,700 for a typical top-four side, or roughly 310 extra days a season. The margin was small in 2021-22 and 2025-26.
- **The worst seasons were 2019-20 and 2023-24, at about 1,900 days each.** One spell inflates 2019-20: Phil Jones's 455-day knee injury began in June 2020 and is counted entirely in that season. Without it United would still have been above the median and the top-four average. In 2023-24 the losses were spread across many players (Gore, Shaw, Mount, Martínez and others), and in 2024-25 Lisandro Martínez's 292-day cruciate ligament injury was the largest single spell.
- **Across the league, injury days are only weakly linked to points.** Comparing each club with that season's average, 500 extra reported days goes with about 1.9 fewer points per 38 games. A bootstrap over seasons puts the plausible range at 3.6 fewer to 0.8 more, so the link cannot be told apart from zero. At United's typical excess of about 310 days, injuries would account for a point or two a season at most. That is small next to the fall of 16 points per 38 matches since Ferguson.

So injuries are a real and repeated burden for United, but this data does not make them a main cause of the decline. Three cautions apply. The totals cover recorded spells, not players who played while unfit. Transfermarkt may record high-profile clubs more completely, which would exaggerate United's excess. And days missed do not say how important the injured player was: a first-choice centre-back missing a month matters more than a reserve missing a season.

## Working conclusion

The data supports this narrower answer: since 2013 United have produced fewer points per match, scored less often and conceded more often, with sharp swings between good and poor seasons. That is consistent with problems converting resources into a balanced, high-performing side. United have also lost more reported days to injury than the top-four average in every season since 2017-18, but across the league that burden is worth only a point or two a season, so it does not explain the size of the fall. Leadership and recruitment continuity are plausible explanations, but this dataset cannot establish them as causes.

## What to add next

The companion notebook [`man_utd_deep_dive.ipynb`](man_utd_deep_dive.ipynb) includes match-level shot data since 2000-01, manager spells, home/away splits, half-time states, bookmaker expectations, and a post-2013 shot-share robustness check with season-cluster uncertainty and a later-season holdout. Its enrichment section (section 16) builds xG, player minutes, transfers and injuries from public sources. The injury results are summarised above; the xG, squad-continuity and transfer results are shown in the notebook.

To narrow down causes, the next useful additions are:

1. Shot-level expected goals and chance locations, where consistent historical coverage exists.
2. Transfer fees and sales, wages, player age, minutes, and squad continuity; compare a broader set of clubs and multiple rebuilds.
3. Player importance for injuries (for example minutes or market value of the injured player), substitutions, and tactical indicators by match.
4. Models that account for opponent strength, season effects, and small samples, with uncertainty intervals and time-based validation. The folder has a normalized input schema and aggregation functions for these sources.

These additions would help distinguish recruitment, tactical fit, injuries, chance creation, defensive structure, and a rising competitive bar. The current results establish the performance change; they do not yet isolate those mechanisms.

## Data and sources

- Season rows in `data/man_utd_premier_league_seasons.csv` were transcribed from the [Manchester United season-by-season league archive](https://www.unitedhistory.co.uk/manchester-united-season-stats.html). The archive covers all listed seasons through 2025-26.
- Earlier tables can be cross-checked against the [Premier League handbook tables](https://resources.premierleague.pulselive.com/premierleague/document/2025/07/24/99839920-d274-42aa-a2ac-e5612b4f6c61/PL_Handbook_25-26_Digital_24.07.pdf).
- The Premier League confirms the 2024-25 15th-place finish and 42 points in its [season review](https://www.premierleague.com/en/news/4322001), and United's 2025-26 3rd-place finish and 71 points in its [2025-26 standings](https://www.premierleague.com/en/news/4491977/form-guide-and-upcoming-fixtures-in-2025-26-title-race-for-arsenal-aston-villa-chelsea-manchester-city).
- The in-progress 2026-27 snapshot (16 matches, 11 points, 20th) uses results through 21 December 2026 and is shown on the [Premier League fixtures page](https://www.premierleague.com/en/clubs/1/fixtures).
- Injury records come from Transfermarkt injury histories published in [salimt/football-datasets](https://github.com/salimt/football-datasets), matched to clubs with player minutes from the [xgtables.io archive of Understat data](https://www.xgtables.io/understat-data/).
- Leadership and player-registration accounting context comes from United's [2025 SEC annual filing](https://www.sec.gov/Archives/edgar/data/1549107/000110465925091251/manu-20250630x20f.htm) and [December 2025 interim filing](https://www.sec.gov/Archives/edgar/data/1549107/000110465926020486/manu-20251231xex99d1.htm).

From the project folder, run `uv run python man_utd/analysis/man_utd_analysis.py` to print the era/season summaries and regenerate `images/man_utd_trends.png`. The CSV was cross-checked against the archive above on 2026-12-18 (all 34 seasons matched), and `tests/test_man_utd_analysis.py` checks that the era figures in this write-up still match the data.
