"""Match-level data and metrics for the Manchester United deep dive.

Every Premier League match since 2000-01 (when shot counts start) comes from
football-data.co.uk, and the current season from open-matchday. The files are
downloaded on first use and cached in data/cache/, which git ignores: the data
belongs to its providers and is not part of this repository.

The metrics separate *how well a team played* (its share of shots and shots on
target) from *how its chances turned into goals* (finishing and save rates), and
compare results with what bookmakers expected before each match.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent  # the man_utd folder
CACHE_DIR = ROOT / "data" / "cache"
HISTORY_URL = "https://www.football-data.co.uk/mmz4281/{code}/E0.csv"
CURRENT_URL = ("https://raw.githubusercontent.com/oladeeayo/open-matchday/master/data/"
               "ENG_1_premier-league/results_{code}.csv")

FIRST_SEASON = 2000    # 2000-01: the first season with shots and shots on target
CURRENT_SEASON = 2026  # 2026-27, in progress
UNITED = "Man United"
BIG_SIX = ("Arsenal", "Chelsea", "Liverpool", "Man City", "Man United", "Tottenham")
# The current-season source spells a few clubs differently from football-data.
NAME_FIXES = {"Man Utd": "Man United", "Spurs": "Tottenham", "Nottm Forest": "Nott'm Forest",
              "Manchester United": "Man United", "Manchester City": "Man City"}

# Who was in charge on each date: (manager, first day). Checked on 2026-12-22 against
# manutd.com, Reuters, Al Jazeera, ESPN and Sky Sports reports. Ferguson's start
# predates the data. Amorim's first day is approximate (appointed in November 2024),
# but United played no league match between 10 and 24 November 2024.
MANAGERS = [
    ("Ferguson", "1986-11-06"),
    ("Moyes", "2013-07-01"),
    ("Giggs (interim)", "2014-04-23"),
    ("van Gaal", "2014-07-16"),
    ("Mourinho", "2016-05-27"),
    ("Solskjær", "2018-12-19"),
    ("Carrick (interim)", "2021-11-22"),
    ("Rangnick (interim)", "2021-12-03"),
    ("ten Hag", "2022-05-23"),
    ("van Nistelrooy (interim)", "2024-10-28"),
    ("Amorim", "2024-11-11"),
    ("Fletcher (interim)", "2026-01-06"),
    ("Carrick", "2026-01-13"),
    ("Pochettino", "2026-11-18"),
]

HISTORY_COLUMNS = {  # football-data name -> ours
    "Date": "date", "HomeTeam": "home", "AwayTeam": "away", "FTHG": "hg", "FTAG": "ag",
    "HTHG": "ht_hg", "HTAG": "ht_ag", "HS": "h_shots", "AS": "a_shots",
    "HST": "h_sot", "AST": "a_sot", "HY": "h_yellow", "AY": "a_yellow",
    "HR": "h_red", "AR": "a_red", "B365H": "odds_h", "B365D": "odds_d", "B365A": "odds_a",
}
CURRENT_COLUMNS = {
    "date": "date", "home": "home", "away": "away", "ft_home": "hg", "ft_away": "ag",
    "ht_home": "ht_hg", "ht_away": "ht_ag", "home_shots": "h_shots", "away_shots": "a_shots",
    "home_target": "h_sot", "away_target": "a_sot", "home_yellow": "h_yellow",
    "away_yellow": "a_yellow", "home_red": "h_red", "away_red": "a_red",
}
MATCH_COLUMNS = ["season", *HISTORY_COLUMNS.values()]


def season_code(start_year: int) -> str:
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def season_label(start_year: int) -> str:
    return f"{start_year}-{(start_year + 1) % 100:02d}"


# Some hosts (raw.githubusercontent.com among them) throttle Python's default
# "Python-urllib" user agent until requests time out, so send a plain, generic one.
USER_AGENT = "premier-league-analysis/1.0"


def _download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read()
    except Exception as exc:
        raise RuntimeError(f"Could not download {url}") from exc


def _read_cached(url: str, path: Path, refresh: bool, encoding: str = "latin-1") -> pd.DataFrame:
    """Read a CSV from the cache, downloading it first if needed. The file is cached exactly
    as downloaded. Some football-data rows have more fields than the header (extra odds
    columns at the end); only those extra trailing fields are dropped, never a row."""
    downloaded_at = None
    if refresh or not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        raw_bytes = _download(url)
        path.write_bytes(raw_bytes)
        downloaded_at = datetime.now(timezone.utc).isoformat()
    raw_bytes = path.read_bytes()
    manifest_path = path.parent / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    except (OSError, json.JSONDecodeError):
        manifest = {}
    previous = manifest.get(path.name, {})
    manifest[path.name] = {
        "source_url": url,
        "sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "downloaded_at_utc": downloaded_at or previous.get("downloaded_at_utc"),
        "first_seen_at_utc": previous.get("first_seen_at_utc") or datetime.now(timezone.utc).isoformat(),
        "last_read_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    header = pd.read_csv(path, encoding=encoding, nrows=0).columns
    return pd.read_csv(path, encoding=encoding, engine="python",
                       on_bad_lines=lambda fields: fields[:len(header)])


def _standardize(raw: pd.DataFrame, columns: dict[str, str], season: int, **date_args):
    data = pd.DataFrame({ours: raw[theirs] if theirs in raw else np.nan
                         for theirs, ours in columns.items()})
    data["date"] = pd.to_datetime(data["date"], errors="coerce", **date_args)
    for name in ("home", "away"):
        data[name] = data[name].astype("string").str.strip().replace(NAME_FIXES)
    data["season"] = season
    for col in MATCH_COLUMNS:
        if col not in data:
            data[col] = np.nan
    numeric = [c for c in MATCH_COLUMNS if c not in ("season", "date", "home", "away")]
    data[numeric] = data[numeric].apply(pd.to_numeric, errors="coerce")
    return data.dropna(subset=["date", "home", "away", "hg", "ag"])[MATCH_COLUMNS]


def check_season(season_matches: pd.DataFrame, season: int) -> None:
    """A completed season must be a 20-club, 380-match double round robin."""
    clubs = set(season_matches.home) | set(season_matches.away)
    pairs = set(zip(season_matches.home, season_matches.away))
    expected_pairs = {(home, away) for home in clubs for away in clubs if home != away}
    appearances = pd.concat([season_matches.home, season_matches.away]).value_counts()
    if (len(season_matches) != 380 or len(clubs) != 20 or len(pairs) != 380
            or pairs != expected_pairs or not appearances.eq(38).all()):
        raise ValueError(f"Season {season_label(season)} is incomplete or inconsistent: "
                         f"{len(season_matches)} matches, {len(clubs)} clubs.")


def check_current_season(season_matches: pd.DataFrame, season: int) -> None:
    """Check an in-progress season for impossible clubs, duplicate fixtures, or over-play."""
    clubs = set(season_matches.home) | set(season_matches.away)
    pairs = list(zip(season_matches.home, season_matches.away))
    appearances = pd.concat([season_matches.home, season_matches.away]).value_counts()
    if (len(season_matches) > 380 or len(clubs) > 20 or any(h == a for h, a in pairs)
            or len(set(pairs)) != len(pairs) or not appearances.le(38).all()):
        raise ValueError(f"Current season {season_label(season)} contains inconsistent fixtures: "
                         f"{len(season_matches)} matches, {len(clubs)} clubs.")


def load_matches(first: int = FIRST_SEASON, current: int | None = CURRENT_SEASON,
                 cache_dir: Path = CACHE_DIR, refresh_current: bool = True) -> pd.DataFrame:
    """All matches from `first` up to and including the in-progress `current` season.

    Completed seasons are downloaded once and then read from the cache; the current
    season is downloaded again each time unless refresh_current is False. With
    current=None only completed seasons (up to CURRENT_SEASON - 1) are loaded.
    Bookmaker odds (Bet365) exist from 2002-03, but not for the current season.
    """
    parts = []
    last_complete = (current if current is not None else CURRENT_SEASON) - 1
    for season in range(first, last_complete + 1):
        code = season_code(season)
        raw = _read_cached(HISTORY_URL.format(code=code), cache_dir / f"E0_{code}.csv",
                           refresh=False)
        data = _standardize(raw, HISTORY_COLUMNS, season, dayfirst=True, format="mixed")
        check_season(data, season)
        parts.append(data)
    if current is not None:
        code = season_code(current)
        raw = _read_cached(CURRENT_URL.format(code=code), cache_dir / f"results_{code}.csv",
                           refresh=refresh_current)
        current_matches = _standardize(raw, CURRENT_COLUMNS, current)
        check_current_season(current_matches, current)
        parts.append(current_matches)
    matches = pd.concat(parts, ignore_index=True)
    return matches.sort_values(["date", "home"]).reset_index(drop=True)


def implied_probabilities(odds_h, odds_d, odds_a) -> np.ndarray:
    """Bookmaker odds -> home/draw/away probabilities, with the bookmaker's margin removed
    by scaling the three to sum to 1. Rows with any odds missing come out as NaN."""
    inverse = 1.0 / np.column_stack([odds_h, odds_d, odds_a]).astype(float)
    return inverse / inverse.sum(axis=1, keepdims=True)


def manager_on(dates) -> pd.Series:
    """United's manager on each date."""
    starts = pd.to_datetime([start for _, start in MANAGERS])
    names = np.array([name for name, _ in MANAGERS])
    dates = pd.to_datetime(pd.Series(dates))
    index = np.searchsorted(starts.values, dates.values, side="right") - 1
    if (index < 0).any():
        raise ValueError("A date is before the first manager in MANAGERS.")
    return pd.Series(names[index], index=dates.index)


def team_matches(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per club per match, from that club's point of view."""
    probs = implied_probabilities(matches.odds_h, matches.odds_d, matches.odds_a)
    sides = []
    for venue, us, them, p_win, p_loss in (("home", "h", "a", probs[:, 0], probs[:, 2]),
                                           ("away", "a", "h", probs[:, 2], probs[:, 0])):
        side = pd.DataFrame({
            "season": matches.season, "date": matches.date, "venue": venue,
            "team": matches["home" if venue == "home" else "away"],
            "opponent": matches["away" if venue == "home" else "home"],
            "gf": matches[f"{us}g"], "ga": matches[f"{them}g"],
            "ht_gf": matches[f"ht_{us}g"], "ht_ga": matches[f"ht_{them}g"],
            "shots": matches[f"{us}_shots"], "shots_against": matches[f"{them}_shots"],
            "sot": matches[f"{us}_sot"], "sot_against": matches[f"{them}_sot"],
            "yellow": matches[f"{us}_yellow"], "red": matches[f"{us}_red"],
            "p_win": p_win, "p_draw": probs[:, 1], "p_loss": p_loss,
        })
        sides.append(side)
    tm = pd.concat(sides, ignore_index=True)
    tm["points"] = np.select([tm.gf > tm.ga, tm.gf == tm.ga], [3, 1], 0)
    tm["result"] = np.select([tm.gf > tm.ga, tm.gf == tm.ga], ["win", "draw"], "loss")
    # Points a club was expected to take, judging by the pre-match odds.
    tm["market_points"] = 3 * tm.p_win + tm.p_draw
    tm["ht_state"] = np.select([tm.ht_gf > tm.ht_ga, tm.ht_gf == tm.ht_ga], ["leading", "level"],
                               "trailing")
    tm.loc[tm.ht_gf.isna() | tm.ht_ga.isna(), "ht_state"] = pd.NA
    tm["big_six_opponent"] = tm.opponent.isin(BIG_SIX)
    return tm.sort_values(["date", "team"]).reset_index(drop=True)


def ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return numerator / denominator.where(denominator > 0)


def add_rates(table: pd.DataFrame) -> pd.DataFrame:
    """Rates from summed counts (never an average of per-match ratios)."""
    t = table
    t["ppg"] = t.points / t.played
    t["points_per_38"] = 38 * t.ppg
    t["gf_per_game"] = t.gf / t.played
    t["ga_per_game"] = t.ga / t.played
    t["shot_share"] = ratio(t.shots, t.shots + t.shots_against)
    t["sot_share"] = ratio(t.sot, t.sot + t.sot_against)
    t["sot_per_game"] = t.sot / t.played
    t["sot_against_per_game"] = t.sot_against / t.played
    t["conversion"] = ratio(t.gf, t.sot)              # goals per shot on target
    t["save_rate"] = 1 - ratio(t.ga, t.sot_against)   # share of shots on target saved
    t["pdo"] = 100 * (t.conversion + t.save_rate)    # descriptive combined shooting/save ratio
    t["market_ppg"] = ratio(t.market_points, t.market_played)
    t["points_vs_market"] = t.ppg - t.market_ppg
    return t


SUM_COLUMNS = ["points", "gf", "ga", "shots", "shots_against", "sot", "sot_against",
               "yellow", "red"]


def summarize(tm: pd.DataFrame, by) -> pd.DataFrame:
    """Totals and rates for any grouping of team-match rows."""
    grouped = tm.groupby(by, observed=True)
    table = grouped[SUM_COLUMNS].sum(min_count=1)
    table["played"] = grouped.size()
    table["wins"] = grouped["result"].apply(lambda r: int((r == "win").sum()))
    with_odds = tm.dropna(subset=["market_points"])
    table["market_points"] = with_odds.groupby(by, observed=True)["market_points"].sum()
    table["market_played"] = with_odds.groupby(by, observed=True).size()
    table[["market_points", "market_played"]] = table[["market_points", "market_played"]].fillna(0)
    return add_rates(table)


def season_table(tm: pd.DataFrame) -> pd.DataFrame:
    """One row per club per season, with its league position.

    Positions use points, then goal difference, then goals scored. Point deductions
    (Everton and Nottingham Forest in 2023-24) are not applied; they did not affect
    who finished in the top four.
    """
    table = summarize(tm, ["season", "team"]).reset_index()
    table["gd"] = table.gf - table.ga
    table = table.sort_values(["season", "points", "gd", "gf"], ascending=[True, False, False, False])
    table["position"] = table.groupby("season").cumcount() + 1
    table["season_label"] = table.season.map(season_label)
    return table.reset_index(drop=True)


def tag_opponent_finish(tm: pd.DataFrame, seasons: pd.DataFrame) -> pd.DataFrame:
    """Tag opponents by their finish in the same season for retrospective comparisons."""
    positions = seasons[["season", "team", "position"]].rename(
        columns={"team": "opponent", "position": "opponent_position"})
    tagged = tm.merge(positions, on=["season", "opponent"], how="left", validate="many_to_one")
    if tagged.opponent_position.isna().any():
        raise ValueError("Some opponents have no season position")
    tagged["top_six_finisher"] = tagged.opponent_position <= 6
    return tagged


def united_matches(tm: pd.DataFrame) -> pd.DataFrame:
    """United's matches, each tagged with the manager and with the Ferguson/after split."""
    united = tm.loc[tm.team == UNITED].copy()
    united["manager"] = manager_on(united.date).to_numpy()
    united["era"] = np.where(united.manager == "Ferguson", "Ferguson", "After Ferguson")
    return united.reset_index(drop=True)


def manager_table(united: pd.DataFrame, min_matches: int = 20) -> pd.DataFrame:
    """Each United manager's league record, in order of appointment."""
    table = summarize(united, "manager")
    order = [name for name, _ in MANAGERS if name in table.index]
    table = table.loc[order]
    first = united.groupby("manager").date.min()
    last = united.groupby("manager").date.max()
    table["from"], table["to"] = first.loc[order].dt.date, last.loc[order].dt.date
    return table.loc[table.played >= min_matches]


def rolling_form(united: pd.DataFrame, window: int = 10) -> pd.Series:
    """Points per game over the last `window` league matches."""
    return united.points.rolling(window, min_periods=window).mean()


def game_state_outcomes(tm: pd.DataFrame, by) -> pd.DataFrame:
    """Share of matches won, drawn and lost from each half-time state."""
    known = tm.dropna(subset=["ht_state"])
    counts = known.groupby([*np.atleast_1d(by), "ht_state", "result"], observed=True).size()
    shares = counts / counts.groupby(level=list(range(counts.index.nlevels - 1))).transform("sum")
    return shares.unstack("result").fillna(0)[["win", "draw", "loss"]]


def persistence(seasons: pd.DataFrame, metrics: list[str]) -> pd.Series:
    """How well a club's metric in one season predicts the same metric the next season:
    the correlation between consecutive seasons of the same club. This measures
    persistence, not whether a metric represents skill or luck."""
    nxt = seasons[["season", "team", *metrics]].copy()
    nxt["season"] -= 1
    pairs = seasons.merge(nxt, on=["season", "team"], suffixes=("", "_next"))
    return pd.Series({m: pairs[m].corr(pairs[f"{m}_next"]) for m in metrics})


def fit_line(x: pd.Series, y: pd.Series) -> dict:
    """Descriptive least-squares association y = slope * x + intercept, with in-sample R²."""
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    r2 = 1 - np.sum((y - fitted) ** 2) / np.sum((y - y.mean()) ** 2)
    return {"slope": float(slope), "intercept": float(intercept), "r2": float(r2)}


def bootstrap_slope_by_season(frame: pd.DataFrame, feature: str, target: str = "ppg",
                              season: str = "season", n_boot: int = 2000,
                              seed: int = 42) -> tuple[float, float]:
    """Cluster-bootstrap a descriptive slope by resampling whole seasons."""
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")
    groups = [group for _, group in frame.groupby(season, sort=True)]
    if len(groups) < 2:
        raise ValueError("At least two seasons are required for a cluster bootstrap")
    rng = np.random.default_rng(seed)
    slopes = np.empty(n_boot)
    for i in range(n_boot):
        sample = rng.integers(0, len(groups), size=len(groups))
        boot = pd.concat([groups[j] for j in sample], ignore_index=True)
        slopes[i] = fit_line(boot[feature], boot[target])["slope"]
    return tuple(np.percentile(slopes, [2.5, 97.5]).astype(float))


def temporal_holdout(frame: pd.DataFrame, feature: str, train_start: int = 2013,
                     train_end: int = 2017, target: str = "ppg") -> dict:
    """Hold out later completed seasons to check whether a season-level association travels.

    This evaluates full-season team metrics against full-season points, so it is a
    robustness diagnostic, not a prospective match forecast or causal estimate.
    """
    train = frame.loc[frame.season.between(train_start, train_end)].dropna(
        subset=[feature, target])
    test = frame.loc[frame.season > train_end].dropna(subset=[feature, target])
    if train.empty or test.empty:
        raise ValueError("The requested temporal holdout has an empty train or test period")
    line = fit_line(train[feature], train[target])
    prediction = line["slope"] * test[feature] + line["intercept"]
    baseline = np.full(len(test), train[target].mean())
    denominator = np.square(test[target] - test[target].mean()).sum()
    return {
        "train_seasons": int(train.season.nunique()),
        "test_seasons": int(test.season.nunique()),
        "test_team_seasons": int(len(test)),
        "train_r2": line["r2"],
        "test_r2": float(1 - np.square(test[target] - prediction).sum() / denominator),
        "test_mae": float(np.abs(test[target] - prediction).mean()),
        "baseline_mae": float(np.abs(test[target] - baseline).mean()),
    }


def needed_x(line: dict, target_y: float) -> float:
    """The x a club typically needs to reach target_y on a fitted line."""
    return (target_y - line["intercept"]) / line["slope"]


def benchmarks(seasons: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Average of each metric for champions, the top four, and mid-table (8th-12th)."""
    groups = {"Champions": seasons.position == 1,
              "Top four": seasons.position <= 4,
              "8th-12th": seasons.position.between(8, 12)}
    return pd.DataFrame({name: seasons.loc[mask, metrics].mean() for name, mask in groups.items()}).T


# Shots on target were counted more generously before 2013-14: league-wide they fall from
# about 7.1 to 4.5 per club per match that summer while goals stay flat. Rates built on
# them (conversion, save rate, PDO) are only comparable within a season, so compare them
# with that season's league average. Shares are less exposed to league-wide shifts, but
# can still move if a definition change affects teams' shot mixes differently.
SOT_DEFINITION_CHANGE = 2013
RELATIVE_METRICS = ["conversion", "save_rate", "pdo"]


def league_averages(tm: pd.DataFrame) -> pd.DataFrame:
    """League-wide totals and rates per season."""
    league = summarize(tm, "season")
    league["sot_per_game"] = league.sot / league.played
    return league


def add_league_relative(seasons: pd.DataFrame, tm: pd.DataFrame,
                        metrics=RELATIVE_METRICS) -> pd.DataFrame:
    """Add `<metric>_vs_league`: the club's rate minus the league's rate that season."""
    league = league_averages(tm)[list(metrics)]
    merged = seasons.merge(league, left_on="season", right_index=True, suffixes=("", "_league"))
    for metric in metrics:
        merged[f"{metric}_vs_league"] = merged[metric] - merged[f"{metric}_league"]
    return merged.drop(columns=[f"{m}_league" for m in metrics])


def expected_ppg_from_control(seasons: pd.DataFrame, line: dict) -> pd.Series:
    """Descriptive line reference for PPG at a given share of shots on target."""
    return line["slope"] * seasons.sot_share + line["intercept"]
