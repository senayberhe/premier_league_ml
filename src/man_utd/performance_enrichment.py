"""Optional season-level enrichment metrics for the Manchester United review.

Inputs are provider exports normalized to the schemas documented in the repository README.
This module does not assign a single universal meaning to xG or injury records.
"""
from __future__ import annotations

from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd

import match_analysis as ma
from match_analysis import NAME_FIXES


def _require(frame: pd.DataFrame, columns: set[str], name: str) -> pd.DataFrame:
    """Check the columns exist and return a copy with club names in the match data's
    spelling, so a provider's "Manchester United" still matches "Man United"."""
    missing = columns - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {', '.join(sorted(missing))}")
    frame = frame.copy()
    frame["team"] = frame["team"].astype("string").str.strip().replace(NAME_FIXES)
    return frame


def _sum_reported(values: pd.Series) -> float:
    """Sum of reported values; missing (not zero) when nothing was reported."""
    return values.sum(min_count=1)


def summarize_xg(matches: pd.DataFrame) -> pd.DataFrame:
    """Summarize one team-match row per team per match; preserve model label."""
    matches = _require(matches, {"season", "team", "match_date", "xg_for", "xg_against",
                                 "source_model"}, "xG matches")
    if matches.duplicated(["season", "team", "match_date"]).any():
        raise ValueError("xG matches contain duplicate season/team/match_date rows")
    if matches[["xg_for", "xg_against"]].isna().any().any():
        raise ValueError("xG fields contain missing values")
    if (matches[["xg_for", "xg_against"]] < 0).any().any():
        raise ValueError("xG values cannot be negative")
    summary = (matches.groupby(["season", "team", "source_model"], as_index=False)
               .agg(matches=("xg_for", "size"), xg_for_pg=("xg_for", "mean"),
                    xg_against_pg=("xg_against", "mean")))
    summary["xg_diff_pg"] = summary.xg_for_pg - summary.xg_against_pg
    return summary


def summarize_transfers(transfers: pd.DataFrame) -> pd.DataFrame:
    """Sum reported fee amounts by club-season. A direction with no known fee stays
    missing rather than becoming 0, so "no data" never reads as "spent nothing"."""
    transfers = _require(transfers, {"season", "team", "direction", "fee_eur_m"}, "transfers")
    if not transfers["direction"].isin(["in", "out"]).all():
        raise ValueError("transfer direction must be 'in' or 'out'")
    if (transfers.fee_eur_m.dropna() < 0).any():
        raise ValueError("transfer fees cannot be negative")
    rows = []
    for (season, team), group in transfers.groupby(["season", "team"]):
        ins = _sum_reported(group.loc[group.direction == "in", "fee_eur_m"])
        outs = _sum_reported(group.loc[group.direction == "out", "fee_eur_m"])
        rows.append({"season": season, "team": team,
                     "transfer_in_count": int((group.direction == "in").sum()),
                     "transfer_out_count": int((group.direction == "out").sum()),
                     "known_in_fee_eur_m": float(ins), "known_out_fee_eur_m": float(outs),
                     # Net is only known when both directions have at least one known fee.
                     "known_net_fee_eur_m": float(ins - outs),
                     "fee_coverage": float(group.fee_eur_m.notna().mean())})
    return pd.DataFrame(rows)


def squad_continuity(appearances: pd.DataFrame) -> pd.DataFrame:
    """Minutes-share overlap between consecutive seasons (0=no overlap, 1=identical).

    `season` is the start year (2024 for 2024-25). Only truly consecutive seasons are
    compared: if a season is missing from the file, the seasons around the gap are not
    treated as adjacent.
    """
    appearances = _require(appearances, {"season", "team", "player", "minutes"}, "appearances")
    if (appearances.minutes < 0).any():
        raise ValueError("player minutes cannot be negative")
    totals = (appearances.groupby(["season", "team", "player"], as_index=False).minutes.sum())
    team_minutes = totals.groupby(["season", "team"]).minutes.transform("sum")
    totals["share"] = totals.minutes / team_minutes.replace(0, np.nan)
    seasons = sorted(totals.season.unique())
    rows = []
    for previous, current in zip(seasons, seasons[1:]):
        if current != previous + 1:
            continue
        old = totals.loc[totals.season == previous]
        new = totals.loc[totals.season == current]
        for team in sorted(set(old.team) & set(new.team)):
            a = old.loc[old.team == team].set_index("player").share
            b = new.loc[new.team == team].set_index("player").share
            overlap = pd.concat([a, b], axis=1).fillna(0).min(axis=1).sum()
            rows.append({"team": team, "from_season": previous, "to_season": current,
                         "minutes_share_overlap": float(overlap)})
    return pd.DataFrame(rows)


def summarize_availability(injuries: pd.DataFrame) -> pd.DataFrame:
    """Aggregate explicitly reported missed days/matches; never infer unreported absences.
    A total stays missing (not 0) when no record in the group reports it."""
    injuries = _require(injuries, {"season", "team", "player", "days_missed", "matches_missed",
                                   "source"}, "injury records")
    if (injuries[["days_missed", "matches_missed"]].dropna() < 0).any().any():
        raise ValueError("missed days and matches cannot be negative")
    summary = (injuries.groupby(["season", "team", "source"], as_index=False)
               .agg(players_with_records=("player", "nunique"),
                    reported_spell_days=("days_missed", _sum_reported),
                    reported_matches_missed=("matches_missed", _sum_reported),
                    injury_records=("player", "size")))
    unique_days = injuries.groupby(["season", "team", "source"]).apply(
        _unique_reported_days, include_groups=False).reset_index(drop=True)
    summary["reported_days_missed"] = unique_days.to_numpy()
    return summary


# --- Building the inputs from public sources -------------------------------------------
#
# Two of the four inputs can be built from free public files. Both are downloaded once into
# the ignored cache, converted to the schemas above, and checked against the match data
# before anything is written. Neither belongs to this project, so the results stay in the
# ignored data/enrichment/ folder.
#
# - xG and player minutes: Understat's figures for completed seasons from 2017-18, as
#   archived by xgtables.io (credit Understat when publishing).
# - Transfers: Transfermarkt fees collected by github.com/ewenme/transfers, which stops
#   after 2022-23. Loans are left out; "free transfer" counts as a known fee of 0.
#
# - Injuries: Transfermarkt injury histories collected by github.com/salimt/football-datasets.
#   They name players but not clubs, so each injured player is matched by name to the club
#   he played league minutes for that season (from the Understat minutes above). See
#   injuries_from_transfermarkt for the rules that keep namesakes out.

ENRICHMENT_DIR = ma.ROOT / "data" / "enrichment"
RAW_DIR = ma.CACHE_DIR / "enrichment"
XG_ARCHIVE_URL = "https://www.xgtables.io/history/epl/{season}/{name}.csv"
XG_SEASONS = range(2017, ma.CURRENT_SEASON)  # the archive starts in 2017-18
XG_SOURCE = "Understat (xgtables.io archive)"
SALIMT_URL = ("https://raw.githubusercontent.com/salimt/football-datasets/main/datalake/"
              "transfermarkt/{path}")
INJURY_FILES = {"injuries": "player_injuries/player_injuries_updated_20260929.csv",
                "profiles": "player_profiles/player_profiles.csv",
                "market_values": "player_market_value/player_market_value.csv"}
INJURY_SOURCE = "Transfermarkt (salimt/football-datasets)"
TRANSFERS_URL = ("https://raw.githubusercontent.com/ewenme/transfers/master/data/"
                 "premier-league.csv")

# Provider spellings -> the match data's spelling. Anything not listed only loses a trailing
# " FC" / " AFC"; check_clubs then fails loudly if a name still doesn't match.
PROVIDER_NAMES = {
    "Manchester City": "Man City", "Manchester United": "Man United",
    "Newcastle United": "Newcastle", "Nottingham Forest": "Nott'm Forest",
    "West Bromwich Albion": "West Brom", "Wolverhampton Wanderers": "Wolves",
    "Tottenham Hotspur": "Tottenham", "Brighton & Hove Albion": "Brighton",
    "Queens Park Rangers": "QPR", "West Ham United": "West Ham", "Leeds United": "Leeds",
    "Leicester City": "Leicester", "Norwich City": "Norwich", "Hull City": "Hull",
    "Stoke City": "Stoke", "Swansea City": "Swansea", "Cardiff City": "Cardiff",
    "Birmingham City": "Birmingham", "Blackburn Rovers": "Blackburn",
    "Bolton Wanderers": "Bolton", "Bradford City": "Bradford", "Charlton Athletic": "Charlton",
    "Coventry City": "Coventry", "Derby County": "Derby", "Huddersfield Town": "Huddersfield",
    "Ipswich Town": "Ipswich", "Wigan Athletic": "Wigan", "Luton Town": "Luton",
    "AFC Bournemouth": "Bournemouth", "Sunderland AFC": "Sunderland",
}


def club_name(name: str) -> str:
    """A provider's club name in the match data's spelling."""
    name = str(name).strip()
    if name in PROVIDER_NAMES:
        return PROVIDER_NAMES[name]
    for suffix in (" AFC", " FC"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
    return NAME_FIXES.get(name, name)


def check_clubs(frame: pd.DataFrame, matches: pd.DataFrame, name: str) -> None:
    """Every club in `frame` must have played in the league that season."""
    played = (pd.concat([matches[["season", "home"]].rename(columns={"home": "team"}),
                         matches[["season", "away"]].rename(columns={"away": "team"})])
              .drop_duplicates())
    pairs = frame[["season", "team"]].drop_duplicates()
    unknown = pairs.merge(played, how="left", indicator=True).query("_merge == 'left_only'")
    if not unknown.empty:
        examples = ", ".join(f"{t} ({ma.season_label(s)})" for s, t in
                             unknown[["season", "team"]].head(5).itertuples(index=False))
        raise ValueError(f"{name}: clubs not in that season's matches: {examples}")


def _archive(season: int, name: str, refresh: bool = False) -> pd.DataFrame:
    return ma._read_cached(XG_ARCHIVE_URL.format(season=season, name=name),
                           RAW_DIR / f"xgtables_{season}_{name}.csv", refresh, encoding="utf-8")


def xg_from_fixtures(fixtures: pd.DataFrame) -> pd.DataFrame:
    """Two rows per match (one per club) in the xg_team_matches.csv schema. Uses the xG
    Understat published, falling back to the archive's own sum of shot xG."""
    home_xg = fixtures.home_published_xg.fillna(fixtures.home_xg)
    away_xg = fixtures.away_published_xg.fillna(fixtures.away_xg)
    score = fixtures.score.astype("string").str.extract(r"^(\d+)\s*[-:]\s*(\d+)$")
    home_goals, away_goals = score[0].astype("Int64"), score[1].astype("Int64")
    if score.isna().any().any():
        raise ValueError("xG fixtures contain an unparseable score")
    sides = [(fixtures.home, fixtures.away, "home", home_xg, away_xg, home_goals, away_goals),
             (fixtures.away, fixtures.home, "away", away_xg, home_xg, home_goals, away_goals)]
    rows = pd.concat([pd.DataFrame({"season": fixtures.season, "team": team.map(club_name),
                                    "opponent": opponent.map(club_name), "venue": venue,
                                    "match_date": fixtures.date, "home_goals": hg,
                                    "away_goals": ag, "xg_for": xg_for,
                                    "xg_against": xg_against, "source_model": XG_SOURCE})
                      for team, opponent, venue, xg_for, xg_against, hg, ag in sides],
                     ignore_index=True)
    return rows.sort_values(["season", "match_date", "team"]).reset_index(drop=True)


def minutes_from_appearances(appearances: pd.DataFrame, fixtures: pd.DataFrame) -> pd.DataFrame:
    """League minutes per player per club-season, in the player_appearances.csv schema.
    The player column carries Understat's id so two players with one name stay apart."""
    teams = fixtures[["fixture_id", "home", "away"]]
    rows = appearances.merge(teams, on="fixture_id", how="left", validate="many_to_one")
    if rows.home.isna().any():
        raise ValueError("Some appearances refer to fixtures that are not in the fixtures file")
    rows["team"] = np.where(rows.side == "h", rows.home, rows.away)
    rows["team"] = rows.team.map(club_name)
    rows["player"] = rows.player + " #" + rows.player_id.astype(str)
    return (rows.groupby(["season", "team", "player"], as_index=False).minutes.sum()
            .sort_values(["season", "team", "minutes"], ascending=[True, True, False]))


def check_xg_against_matches(xg: pd.DataFrame, matches: pd.DataFrame) -> None:
    """Verify every xG archive fixture, club, date and score against match results."""
    required = {"season", "team", "opponent", "venue", "match_date", "home_goals", "away_goals"}
    missing = required - set(xg.columns)
    if missing:
        raise ValueError(f"xG fixtures are missing schedule fields: {', '.join(sorted(missing))}")
    check_clubs(xg, matches, "xG")
    if xg.duplicated(["season", "team", "match_date"]).any():
        raise ValueError("xG archive contains duplicate club-match rows")
    home = xg.loc[xg.venue == "home"]
    away = xg.loc[xg.venue == "away"]
    if len(home) != len(away):
        raise ValueError("xG archive does not have one home and one away row per match")
    if not xg.venue.isin(["home", "away"]).all():
        raise ValueError("xG archive has an invalid venue")
    archive = home[["season", "match_date", "team", "opponent", "home_goals", "away_goals"]].copy()
    archive = archive.rename(columns={"team": "home", "opponent": "away"})
    archive["date_key"] = pd.to_datetime(archive.match_date, errors="raise").dt.normalize()
    archive_keys = set(archive[["season", "date_key", "home", "away", "home_goals", "away_goals"]]
                       .itertuples(index=False, name=None))
    actual = matches.loc[matches.season.isin(xg.season),
                         ["season", "date", "home", "away", "hg", "ag"]].copy()
    actual["date_key"] = pd.to_datetime(actual.date, errors="raise").dt.normalize()
    actual_keys = set(actual[["season", "date_key", "home", "away", "hg", "ag"]]
                      .itertuples(index=False, name=None))
    if archive_keys != actual_keys:
        missing_matches = len(actual_keys - archive_keys)
        extra_matches = len(archive_keys - actual_keys)
        raise ValueError("xG archive fixtures do not match results by date, clubs and score "
                         f"({missing_matches} missing, {extra_matches} extra)")
    per_season = xg.groupby("season").size()
    if not per_season.eq(760).all():
        raise ValueError(f"xG seasons without 380 matches: {per_season[per_season != 760].to_dict()}")


def _unique_reported_days(group: pd.DataFrame) -> float:
    """Union dated injury spells per player; keep undated records as reported sums."""
    if not pd.to_numeric(group.days_missed, errors="coerce").notna().any():
        return np.nan
    total = 0.0
    for _, player in group.groupby("player", dropna=False):
        days = pd.to_numeric(player.days_missed, errors="coerce")
        if "from_date" not in player:
            if days.notna().any():
                total += float(days.sum(min_count=1))
            continue
        starts = pd.to_datetime(player.from_date, errors="coerce")
        dated = days.notna() & starts.notna() & (days > 0)
        intervals = sorted((start.normalize(),
                            (start + pd.to_timedelta(int(duration) - 1, unit="D")).normalize())
                           for start, duration in zip(starts[dated], days[dated]))
        merged = []
        for start, end in intervals:
            if merged and start <= merged[-1][1] + pd.Timedelta(days=1):
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        total += sum((end - start).days + 1 for start, end in merged)
        undated = days[~dated]
        if undated.notna().any():
            total += float(undated.sum())
    return total


def transfers_from_ewenme(raw: pd.DataFrame) -> pd.DataFrame:
    """Permanent transfers in the transfers.csv schema. Loans, loan fees and returns from
    loan are dropped; "-" and "?" are unknown fees; "free transfer" is a known fee of 0."""
    fee_text = raw.fee.astype(str).str.lower()
    permanent = raw.loc[~fee_text.str.contains("loan")].copy()
    return pd.DataFrame({"season": permanent.year.astype(int),
                         "team": permanent.club_name.map(club_name),
                         "direction": permanent.transfer_movement,
                         "fee_eur_m": permanent.fee_cleaned,
                         "player": permanent.player_name,
                         "window": permanent.transfer_period}).reset_index(drop=True)


# Letters that are not an accented a-z, so removing accents would delete them.
PLAIN_LETTERS = str.maketrans({"ı": "i", "ł": "l", "Ł": "L", "ø": "o", "Ø": "O", "đ": "d", "Đ": "D",
                               "ð": "d", "Ð": "D", "þ": "th", "Þ": "Th", "æ": "ae", "Æ": "Ae",
                               "œ": "oe", "Œ": "Oe", "ß": "ss"})


def player_key(name: str) -> str:
    """A spelling-insensitive player name: no accents, punctuation, case, or Transfermarkt's
    "(12345)" id suffix, and no " #12345" Understat id suffix."""
    name = re.sub(r"\s*(\(\d+\)|#\d+)$", "", str(name)).translate(PLAIN_LETTERS)
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z ]", "", name.replace("-", " ")).strip()


def season_from_label(label: str) -> float:
    """Transfermarkt's "24/25" -> 2024 (start year); anything else -> NaN."""
    match = re.fullmatch(r"(\d{2})/(\d{2})", str(label).strip())
    if not match:
        return np.nan
    start = 2000 + int(match.group(1))
    return float(start - 100 if start > ma.CURRENT_SEASON + 1 else start)


def resolve_players(profiles: pd.DataFrame, market_values: pd.DataFrame,
                    min_value: float = 5e6, margin: float = 5.0) -> pd.Series:
    """Map each name key to one Transfermarkt player_id, or leave it out when unsure.

    A name held by one player is kept. When several players share a name, the most
    valuable one is kept only if his peak market value is at least `min_value` and at
    least `margin` times the next namesake's: a Premier League player is nearly always
    the clear standout. Otherwise the name is dropped, which undercounts rather than
    giving one player another player's injuries.
    """
    peak = market_values.groupby("player_id").value.max()
    players = profiles[["player_id", "player_name"]].copy()
    players["key"] = players.player_name.map(player_key)
    players["peak"] = players.player_id.map(peak).fillna(0.0)
    players = players.sort_values(["key", "peak"], ascending=[True, False])
    grouped = players.groupby("key")
    best = grouped.head(1).set_index("key")
    runner_up = grouped.peak.nth(1)
    runner_up.index = players.loc[runner_up.index, "key"]
    runner_up = runner_up.reindex(best.index).fillna(0.0)
    namesakes = grouped.size()
    keep = (namesakes == 1) | ((best.peak >= min_value) & (best.peak >= margin * runner_up))
    return best.loc[keep, "player_id"]


def injuries_from_transfermarkt(injuries: pd.DataFrame, resolved: pd.Series,
                                minutes: pd.DataFrame) -> pd.DataFrame:
    """Injury spells in the injuries.csv schema, attributed to Premier League clubs.

    A spell counts for a club when (1) its season parses, (2) the player's name resolves
    to exactly this Transfermarkt player (resolve_players), and (3) the player played
    league minutes for exactly one club that season. Players who changed club mid-season,
    or who never played a league minute that season, are left out: the totals are a
    lower bound. `matches_missed` counts all competitions, as Transfermarkt reports it.
    When one spell (same player, injury and start date) is listed twice with different
    lengths, as when a first report is later updated, only the longest is kept.
    """
    rows = (injuries.sort_values("days_missed", ascending=False)
            .drop_duplicates(["player_id", "injury_reason", "from_date"]))
    rows["season"] = rows.season_name.map(season_from_label)
    rows = rows.dropna(subset=["season"]).astype({"season": int})
    key_of = pd.Series(resolved.index, index=resolved.to_numpy())
    rows["key"] = rows.player_id.map(key_of)
    rows = rows.dropna(subset=["key"])

    played = minutes[minutes.minutes > 0].copy()
    played["key"] = played.player.map(player_key)
    clubs = played.groupby(["season", "key"]).agg(team=("team", "first"),
                                                  clubs=("team", "nunique"),
                                                  player=("player", "first"))
    clubs = clubs[clubs.clubs == 1].drop(columns="clubs")
    rows = rows.merge(clubs, left_on=["season", "key"], right_index=True, how="inner")
    return pd.DataFrame({
        "season": rows.season, "team": rows.team, "player": rows.player,
        "days_missed": rows.days_missed, "matches_missed": rows.games_missed,
        "source": INJURY_SOURCE, "injury": rows.injury_reason, "from_date": rows.from_date,
    }).sort_values(["season", "team", "from_date"]).reset_index(drop=True)


def _salimt(name: str, refresh: bool) -> pd.DataFrame:
    return ma._read_cached(SALIMT_URL.format(path=INJURY_FILES[name]),
                           RAW_DIR / f"salimt_{name}.csv", refresh, encoding="utf-8")


def build_inputs(out_dir: Path = ENRICHMENT_DIR, matches: pd.DataFrame | None = None,
                 refresh: bool = False) -> dict[str, str]:
    """Build every input that has a public source and is missing from `out_dir`.

    Returns a short status per file. A source that can't be reached is reported, not
    raised, so the notebook still runs offline; a source whose data fails the checks
    raises, because a wrong file is worse than a missing one.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if matches is None:
        matches = ma.load_matches(refresh_current=False)
    status = {}

    xg_path, minutes_path = out_dir / "xg_team_matches.csv", out_dir / "player_appearances.csv"
    if refresh or not (xg_path.exists() and minutes_path.exists()):
        try:
            fixtures = {s: _archive(s, "fixtures", refresh) for s in XG_SEASONS}
            appearances = {s: _archive(s, "appearances", refresh) for s in XG_SEASONS}
        except RuntimeError as error:
            status["xg_team_matches.csv"] = status["player_appearances.csv"] = \
                f"could not download the xG archive ({error})"
        else:
            xg = pd.concat([xg_from_fixtures(f) for f in fixtures.values()], ignore_index=True)
            check_xg_against_matches(xg, matches)
            minutes = pd.concat([minutes_from_appearances(appearances[s], fixtures[s])
                                 for s in XG_SEASONS], ignore_index=True)
            check_clubs(minutes, matches, "player minutes")
            xg.to_csv(xg_path, index=False)
            minutes.to_csv(minutes_path, index=False)
            label = f"{ma.season_label(XG_SEASONS[0])} to {ma.season_label(XG_SEASONS[-1])}"
            status["xg_team_matches.csv"] = f"built: {len(xg):,} club-matches, {label}"
            status["player_appearances.csv"] = f"built: {len(minutes):,} player-seasons, {label}"
    transfers_path = out_dir / "transfers.csv"
    if refresh or not transfers_path.exists():
        try:
            raw = ma._read_cached(TRANSFERS_URL, RAW_DIR / "ewenme_premier_league.csv", refresh,
                                  encoding="utf-8")
        except RuntimeError as error:
            status["transfers.csv"] = f"could not download the transfer file ({error})"
        else:
            transfers = transfers_from_ewenme(raw)
            transfers = transfers[transfers.season >= ma.FIRST_SEASON]
            check_clubs(transfers, matches, "transfers")
            transfers.to_csv(transfers_path, index=False)
            status["transfers.csv"] = (f"built: {len(transfers):,} permanent transfers, "
                                       f"{ma.season_label(transfers.season.min())} to "
                                       f"{ma.season_label(transfers.season.max())}")
    injuries_path = out_dir / "injuries.csv"
    if (refresh or not injuries_path.exists()) and minutes_path.exists():
        try:
            raw = {name: _salimt(name, refresh) for name in INJURY_FILES}
        except RuntimeError as error:
            status["injuries.csv"] = f"could not download the injury files ({error})"
        else:
            resolved = resolve_players(raw["profiles"], raw["market_values"])
            injuries = injuries_from_transfermarkt(raw["injuries"], resolved,
                                                   pd.read_csv(minutes_path))
            check_clubs(injuries, matches, "injuries")
            injuries.to_csv(injuries_path, index=False)
            status["injuries.csv"] = (f"built: {len(injuries):,} injury spells, "
                                      f"{ma.season_label(injuries.season.min())} to "
                                      f"{ma.season_label(injuries.season.max())}")
    elif not injuries_path.exists():
        status["injuries.csv"] = "not built: needs player_appearances.csv first"
    for filename in ("xg_team_matches.csv", "player_appearances.csv", "transfers.csv",
                     "injuries.csv"):
        if filename not in status:
            status[filename] = "present (existing file kept)"
    return dict(sorted(status.items()))


if __name__ == "__main__":
    for filename, message in build_inputs().items():
        print(f"{filename}: {message}")
