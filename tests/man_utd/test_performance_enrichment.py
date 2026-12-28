"""Offline checks for the optional xG, injury, transfer and player-minutes summaries."""
import os

import numpy as np
import pandas as pd
import pytest

import performance_enrichment as pe


def xg_rows(**changes):
    rows = pd.DataFrame({"season": [2024, 2024, 2024], "team": ["Man United"] * 3,
                         "match_date": ["2024-08-16", "2024-08-24", "2024-09-01"],
                         "xg_for": [1.5, 0.5, 1.0], "xg_against": [0.5, 1.5, 2.0],
                         "source_model": ["understat"] * 3})
    return rows.assign(**changes)


def test_xg_summary_averages_per_match():
    summary = pe.summarize_xg(xg_rows()).iloc[0]
    assert summary.matches == 3
    assert np.isclose(summary.xg_for_pg, 1.0) and np.isclose(summary.xg_against_pg, 4 / 3)
    assert np.isclose(summary.xg_diff_pg, 1.0 - 4 / 3)


@pytest.mark.parametrize("bad, message", [
    ({"match_date": ["2024-08-16"] * 3}, "duplicate"),
    ({"xg_for": [1.0, np.nan, 1.0]}, "missing"),
    ({"xg_against": [1.0, -0.1, 1.0]}, "negative"),
])
def test_xg_summary_rejects_bad_rows(bad, message):
    with pytest.raises(ValueError, match=message):
        pe.summarize_xg(xg_rows(**bad))


def test_xg_summary_requires_match_date():
    with pytest.raises(ValueError, match="match_date"):
        pe.summarize_xg(xg_rows().drop(columns="match_date"))


def test_provider_club_names_are_matched_to_the_match_data():
    summary = pe.summarize_xg(xg_rows(team=["Manchester United "] * 3))
    assert summary.team.tolist() == ["Man United"]


def transfers(**changes):
    rows = pd.DataFrame({"season": [2024] * 4, "team": ["Man United"] * 4,
                         "direction": ["in", "in", "out", "out"],
                         "fee_eur_m": [60.0, np.nan, 20.0, 5.0]})
    return rows.assign(**changes)


def test_transfer_summary_sums_known_fees_and_reports_coverage():
    row = pe.summarize_transfers(transfers()).iloc[0]
    assert (row.transfer_in_count, row.transfer_out_count) == (2, 2)
    assert row.known_in_fee_eur_m == 60 and row.known_out_fee_eur_m == 25
    assert row.known_net_fee_eur_m == 35
    assert row.fee_coverage == 0.75


def test_unknown_fees_stay_missing_instead_of_zero():
    row = pe.summarize_transfers(transfers(fee_eur_m=[np.nan, np.nan, 20.0, 5.0])).iloc[0]
    assert np.isnan(row.known_in_fee_eur_m)
    assert np.isnan(row.known_net_fee_eur_m)  # can't know the net without the incoming fees


def test_transfer_summary_rejects_bad_values():
    with pytest.raises(ValueError, match="direction"):
        pe.summarize_transfers(transfers(direction=["in", "loan", "out", "out"]))
    with pytest.raises(ValueError, match="negative"):
        pe.summarize_transfers(transfers(fee_eur_m=[-1.0, 1.0, 1.0, 1.0]))


def appearances(seasons=(2023, 2024)):
    first, second = seasons
    return pd.DataFrame({
        "season": [first, first, first, second, second],
        "team": ["Man United"] * 5,
        "player": ["A", "B", "C", "A", "D"],
        "minutes": [1800, 900, 900, 1800, 1800],
    })


def test_squad_continuity_is_the_overlap_of_minutes_shares():
    row = pe.squad_continuity(appearances()).iloc[0]
    # A played half the minutes in both seasons; B, C and D appear in only one.
    assert (row.from_season, row.to_season) == (2023, 2024)
    assert np.isclose(row.minutes_share_overlap, 0.5)


def test_squad_continuity_skips_gaps_between_seasons():
    assert pe.squad_continuity(appearances(seasons=(2021, 2024))).empty


def test_squad_continuity_rejects_negative_minutes():
    with pytest.raises(ValueError, match="negative"):
        pe.squad_continuity(appearances().assign(minutes=[-1, 1, 1, 1, 1]))


def test_availability_totals_only_reported_values():
    injuries = pd.DataFrame({"season": [2024] * 3, "team": ["Man United"] * 3,
                             "player": ["A", "A", "B"], "days_missed": [10, 5, np.nan],
                             "matches_missed": [np.nan, np.nan, np.nan],
                             "source": ["provider"] * 3})
    row = pe.summarize_availability(injuries).iloc[0]
    assert row.players_with_records == 2 and row.injury_records == 3
    assert row.reported_days_missed == 15
    assert np.isnan(row.reported_matches_missed)  # nothing reported, so not "0 matches"


def test_availability_days_merge_overlapping_spells_for_the_same_player():
    injuries = pd.DataFrame({"season": [2024, 2024, 2024], "team": ["Man United"] * 3,
                             "player": ["A", "A", "B"], "days_missed": [10, 8, 5],
                             "matches_missed": [2, 1, 1], "from_date": [
                                 "2024-08-01", "2024-08-05", "2024-08-01"],
                             "source": ["provider"] * 3})
    row = pe.summarize_availability(injuries).iloc[0]
    assert row.reported_spell_days == 23
    assert row.reported_days_missed == 17  # A's two spells overlap by six days


def test_missing_columns_are_named():
    with pytest.raises(ValueError, match="minutes"):
        pe.squad_continuity(appearances().drop(columns="minutes"))


# --- Building the inputs from public sources (offline, with small hand-made files) ---

@pytest.mark.parametrize("provider, ours", [
    ("Manchester United", "Man United"), ("Arsenal FC", "Arsenal"),
    ("AFC Bournemouth", "Bournemouth"), ("Sunderland AFC", "Sunderland"),
    ("Wolverhampton Wanderers", "Wolves"), (" Chelsea ", "Chelsea"),
])
def test_club_names_map_to_the_match_data(provider, ours):
    assert pe.club_name(provider) == ours


def season_matches():
    return pd.DataFrame({"season": [2024, 2024],
                         "date": pd.to_datetime(["2024-08-16", "2024-08-24"]),
                         "home": ["Man United", "Arsenal"], "away": ["Arsenal", "Man United"],
                         "hg": [1, 2], "ag": [0, 0]})


def test_unknown_clubs_are_named_in_the_error():
    frame = pd.DataFrame({"season": [2024, 2023], "team": ["Man United", "Man United"]})
    with pytest.raises(ValueError, match=r"Man United \(2023-24\)"):
        pe.check_clubs(frame, season_matches(), "xG")
    pe.check_clubs(frame.iloc[:1], season_matches(), "xG")  # a club that played is fine


def fixtures():
    return pd.DataFrame({"season": [2024, 2024], "fixture_id": [1, 2],
                         "date": ["2024-08-16", "2024-08-24"],
                         "home": ["Manchester United", "Arsenal FC"],
                         "away": ["Arsenal FC", "Manchester United"], "score": ["1-0", "2-0"],
                         "home_xg": [1.0, 2.0], "away_xg": [0.5, 0.7],
                         "home_published_xg": [1.1, np.nan], "away_published_xg": [0.6, np.nan]})


def test_xg_archive_must_match_results_by_fixture_date_club_and_score():
    archive = pe.xg_from_fixtures(fixtures())
    actual = season_matches()
    # A complete archive isn't required in this unit fixture; this isolates exact match keys.
    archive = archive.rename(columns={"season": "season"})
    with pytest.raises(ValueError, match="date, clubs and score"):
        pe.check_xg_against_matches(archive, actual.assign(ag=[1, 0]))


def test_xg_rows_give_each_club_its_own_view():
    xg = pe.xg_from_fixtures(fixtures())
    assert len(xg) == 4
    united_home = xg[(xg.team == "Man United") & (xg.match_date == "2024-08-16")].iloc[0]
    assert (united_home.xg_for, united_home.xg_against) == (1.1, 0.6)  # published xG first
    assert (united_home.opponent, united_home.venue, united_home.home_goals, united_home.away_goals) == (
        "Arsenal", "home", 1, 0)
    united_away = xg[(xg.team == "Man United") & (xg.match_date == "2024-08-24")].iloc[0]
    assert (united_away.xg_for, united_away.xg_against) == (0.7, 2.0)  # falls back to shot sum
    assert pe.summarize_xg(xg).matches.tolist() == [2, 2]  # the output fits the xG schema


def test_minutes_are_summed_per_player_and_club():
    appearances = pd.DataFrame({"season": [2024] * 3, "fixture_id": [1, 2, 1],
                                "side": ["h", "a", "a"], "player_id": [7, 7, 9],
                                "player": ["Same Name", "Same Name", "Same Name"],
                                "minutes": [90, 60, 90]})
    minutes = pe.minutes_from_appearances(appearances, fixtures()).set_index(["team", "player"])
    assert minutes.loc[("Man United", "Same Name #7"), "minutes"] == 150
    assert minutes.loc[("Arsenal", "Same Name #9"), "minutes"] == 90  # same name, kept apart


def test_appearances_for_unknown_fixtures_are_an_error():
    appearances = pd.DataFrame({"season": [2024], "fixture_id": [99], "side": ["h"],
                                "player_id": [7], "player": ["A"], "minutes": [90]})
    with pytest.raises(ValueError, match="not in the fixtures"):
        pe.minutes_from_appearances(appearances, fixtures())


def test_transfer_conversion_drops_loans_and_keeps_free_transfers():
    raw = pd.DataFrame({
        "year": [2019] * 6, "club_name": ["Manchester United"] * 6,
        "player_name": list("ABCDEF"), "transfer_movement": ["in", "in", "in", "out", "in", "out"],
        "transfer_period": ["Summer"] * 6,
        "fee": ["€87.00m", "free transfer", "loan transfer", "Loan fee:€3.00m",
                "End of loanMay 31, 2020", "?"],
        "fee_cleaned": [87.0, 0.0, np.nan, 3.0, np.nan, np.nan]})
    transfers = pe.transfers_from_ewenme(raw)
    assert transfers.player.tolist() == ["A", "B", "F"]
    assert transfers.fee_eur_m.tolist()[:2] == [87.0, 0.0] and np.isnan(transfers.fee_eur_m[2])
    assert set(transfers.team) == {"Man United"}


def test_build_inputs_reports_an_unreachable_source_instead_of_failing(monkeypatch, tmp_path):
    def offline(*args, **kwargs):
        raise RuntimeError("no connection")
    monkeypatch.setattr(pe.ma, "_read_cached", offline)
    status = pe.build_inputs(tmp_path, matches=season_matches())
    assert "could not download" in status["xg_team_matches.csv"]
    assert "could not download" in status["transfers.csv"]
    assert not any(tmp_path.glob("*.csv"))  # nothing half-built is left behind


def test_build_inputs_writes_checked_files(monkeypatch, tmp_path):
    monkeypatch.setattr(pe, "XG_SEASONS", range(2024, 2025))
    full = fixtures()
    appearances = pd.DataFrame({"season": [2024], "fixture_id": [1], "side": ["h"],
                                "player_id": [7], "player": ["A"], "minutes": [90]})
    raw_transfers = pd.DataFrame({"year": [2024], "club_name": ["Arsenal FC"],
                                  "player_name": ["B"], "transfer_movement": ["in"],
                                  "transfer_period": ["Summer"], "fee": ["€10.00m"],
                                  "fee_cleaned": [10.0]})

    def fake_read(url, path, refresh, encoding="latin-1"):
        if "salimt" in url:
            raise RuntimeError("injury source unreachable")
        if "fixtures" in url:
            return full
        return appearances if "appearances" in url else raw_transfers
    monkeypatch.setattr(pe.ma, "_read_cached", fake_read)
    # Two fixtures are not a full season, so the 380-match check must stop the xG build.
    with pytest.raises(ValueError, match="380"):
        pe.build_inputs(tmp_path, matches=season_matches())
    monkeypatch.setattr(pe, "check_xg_against_matches", lambda xg, matches: None)
    status = pe.build_inputs(tmp_path, matches=season_matches())
    assert status["xg_team_matches.csv"].startswith("built")
    assert len(pd.read_csv(tmp_path / "xg_team_matches.csv")) == 4
    assert pd.read_csv(tmp_path / "transfers.csv").team.tolist() == ["Arsenal"]
    assert "could not download the injury files" in status["injuries.csv"]
    again = pe.build_inputs(tmp_path, matches=season_matches())  # nothing missing now
    assert again["xg_team_matches.csv"] == again["transfers.csv"] == "present (existing file kept)"


# --- Injuries: matching Transfermarkt players to Premier League clubs ---

@pytest.mark.parametrize("name, key", [
    ("Jurriën Timber (420243)", "jurrien timber"), ("Jurriën Timber #11707", "jurrien timber"),
    ("Chido Obi-Martin", "chido obi martin"), ("N'Golo Kanté", "ngolo kante"),
    # Regression: letters that aren't accented a-z were deleted, so spellings didn't match.
    ("Ferdi Kadıoğlu (369316)", "ferdi kadioglu"), ("Łukasz Fabiański", "lukasz fabianski"),
    ("Martin Ødegaard", "martin odegaard"), ("Kjær", "kjaer"), ("Groß", "gross"),
])
def test_player_keys_ignore_accents_punctuation_and_ids(name, key):
    assert pe.player_key(name) == key


@pytest.mark.parametrize("label, season", [("24/25", 2024), ("99/00", 1999), ("00/01", 2000)])
def test_transfermarkt_season_labels(label, season):
    assert pe.season_from_label(label) == season


def test_unparseable_season_labels_are_missing():
    assert np.isnan(pe.season_from_label("2024"))


def profiles_and_values():
    profiles = pd.DataFrame({"player_id": [1, 2, 3, 4, 5, 6],
                             "player_name": ["Bruno Fernandes (1)", "Bruno Fernandes (2)",
                                             "Fred (3)", "Fred (4)", "Lone Name (5)", "Low Value (6)"]})
    values = pd.DataFrame({"player_id": [1, 1, 2, 3, 4, 6], "value": [8e7, 7e7, 1e5, 3e7, 2e7, 1e5]})
    return profiles, values


def test_namesakes_resolve_only_to_a_clear_standout():
    resolved = pe.resolve_players(*profiles_and_values())
    assert resolved["bruno fernandes"] == 1  # worth far more than his namesake
    assert "fred" not in resolved            # two valuable Freds: too close to call
    assert resolved["lone name"] == 5        # a unique name is kept even without values
    assert resolved["low value"] == 6


def test_injuries_are_attributed_to_the_club_the_player_played_for():
    profiles, values = profiles_and_values()
    resolved = pe.resolve_players(profiles, values)
    injuries = pd.DataFrame({
        "player_id": [1, 1, 1, 2, 3, 5],
        "season_name": ["23/24", "23/24", "23/24", "23/24", "23/24", "23/24"],
        "injury_reason": ["Knee", "Knee", "Ankle", "Back", "Calf", "Hip"],
        "from_date": ["2023-09-01", "2023-09-01", "2024-01-01", "2023-10-01", "2023-11-01",
                      "2023-12-01"],
        "days_missed": [10.0, 30.0, 5.0, 99.0, 20.0, 15.0], "games_missed": [1, 4, 1, 9, 3, 2]})
    minutes = pd.DataFrame({"season": [2023, 2023, 2023, 2023],
                            "team": ["Man United", "Fulham", "Leeds", "Burnley"],
                            "player": ["Bruno Fernandes #1228", "Fred #6817", "Lone Name #9",
                                       "Lone Name #9"],
                            "minutes": [3000, 2000, 900, 400]})
    result = pe.injuries_from_transfermarkt(injuries, resolved, minutes)
    # Bruno's knee spell is listed twice: only the 30-day record stays. The namesake's back
    # injury, the unresolved Fred and the mid-season mover (Lone Name) are all left out.
    assert result.player.tolist() == ["Bruno Fernandes #1228", "Bruno Fernandes #1228"]
    assert set(result.team) == {"Man United"}
    assert sorted(result.days_missed) == [5.0, 30.0]
    assert pe.summarize_availability(result).reported_days_missed.tolist() == [35.0]


def test_injuries_wait_for_player_minutes(monkeypatch, tmp_path):
    def offline(*args, **kwargs):
        raise RuntimeError("no connection")
    monkeypatch.setattr(pe.ma, "_read_cached", offline)
    status = pe.build_inputs(tmp_path, matches=season_matches())
    assert status["injuries.csv"] == "not built: needs player_appearances.csv first"


def skip_without_live_data(reason):
    """Skip a real-data check, unless REQUIRE_LIVE_DATA is set (as in the live-data CI job),
    where missing data means a source broke and must fail loudly."""
    if os.environ.get("REQUIRE_LIVE_DATA"):
        pytest.fail(reason)
    pytest.skip(reason)


def test_injury_figures_in_findings_match_the_real_data():
    """The injury numbers quoted in man_utd_findings.md, rebuilt from the real files."""
    path = pe.ENRICHMENT_DIR / "injuries.csv"
    if not path.exists():
        skip_without_live_data("injuries.csv not built yet; run performance_enrichment.py first")
    import match_analysis as ma
    try:
        matches = ma.load_matches(first=2017, current=None)
    except RuntimeError:
        skip_without_live_data("match data not cached and could not be downloaded")
    tables = ma.season_table(ma.team_matches(matches))
    days = pe.summarize_availability(pd.read_csv(path)).merge(
        tables[["season", "team", "position"]], on=["season", "team"])
    united = days[days.team == ma.UNITED].set_index("season").reported_days_missed
    median = days.groupby("season").reported_days_missed.median()
    top_four = days[days.position <= 4].groupby("season").reported_days_missed.mean()

    assert united.to_dict() == {2017: 1205, 2018: 1567, 2019: 1903, 2020: 1252, 2021: 889,
                                2022: 1082, 2023: 1913, 2024: 1611, 2025: 1029}
    assert (united > median).all() and (united > top_four).all()
    assert united.sum() == 12451 and round(top_four.sum(), -2) == 9700

    club_seasons = days.merge(tables[["season", "team", "ppg"]], on=["season", "team"])
    club_seasons["days_per_500"] = (
        club_seasons.reported_days_missed
        - club_seasons.groupby("season").reported_days_missed.transform("mean")) / 500
    club_seasons["ppg_vs_league"] = (
        club_seasons.ppg - club_seasons.groupby("season").ppg.transform("mean"))
    line = ma.fit_line(club_seasons.days_per_500, club_seasons.ppg_vs_league)
    low, high = ma.bootstrap_slope_by_season(
        club_seasons, "days_per_500", target="ppg_vs_league")
    assert round(line["slope"] * 38, 2) == -1.74
    assert (round(low * 38, 2), round(high * 38, 2)) == (-3.47, 0.79)


def test_xg_figures_in_findings_match_the_real_data():
    """The xG numbers quoted in man_utd_findings.md, rebuilt from the real files."""
    path = pe.ENRICHMENT_DIR / "xg_team_matches.csv"
    if not path.exists():
        skip_without_live_data("xg_team_matches.csv not built yet; run performance_enrichment.py first")
    import match_analysis as ma
    try:
        matches = ma.load_matches(first=2017, current=None)
    except RuntimeError:
        skip_without_live_data("match data not cached and could not be downloaded")
    tables = ma.season_table(ma.team_matches(matches))
    xg = pe.summarize_xg(pd.read_csv(path)).merge(
        tables[["season", "team", "position", "ppg", "ga", "played"]], on=["season", "team"])
    assert len(xg) == 180
    top_four = xg[xg.position <= 4].groupby("season")[["xg_for_pg", "xg_against_pg",
                                                         "xg_diff_pg"]].mean()
    united = xg[xg.team == ma.UNITED].set_index("season")

    assert (united.xg_for_pg < top_four.xg_for_pg).sum() == 8
    assert (united.xg_against_pg > top_four.xg_against_pg).sum() == 8
    assert (united.xg_diff_pg < top_four.xg_diff_pg).all()
    assert round(united.xg_diff_pg.mean(), 2) == 0.31 and round(top_four.xg_diff_pg.mean(), 2) == 0.96
    slope, intercept = np.polyfit(xg.xg_diff_pg, xg.ppg, 1)
    assert round(xg.xg_diff_pg.corr(xg.ppg), 2) == 0.91 and round(slope, 2) == 0.66
    gap = (top_four.xg_diff_pg.mean() - united.xg_diff_pg.mean()) * slope * 38
    assert round(gap) == 16
    beat_line = united.ppg > slope * united.xg_diff_pg + intercept
    assert beat_line.sum() == 7
    conceded_vs_xg = (united.ga - united.xg_against_pg * united.played).sum()
    assert round(conceded_vs_xg) == -45


def test_missing_live_data_fails_when_required(monkeypatch):
    monkeypatch.setenv("REQUIRE_LIVE_DATA", "1")
    with pytest.raises(pytest.fail.Exception, match="source broke"):
        skip_without_live_data("source broke")
    monkeypatch.delenv("REQUIRE_LIVE_DATA")
    with pytest.raises(pytest.skip.Exception):
        skip_without_live_data("no data yet")
