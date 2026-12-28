"""Offline checks for comparing defenders across leagues, on small made-up data."""
import io
import zipfile

import numpy as np
import pandas as pd
import pytest

import defenders as df


def rows(entries, season=2025):
    """Tidy rows: (key, club, minutes, count) with the same count for every statistic."""
    table = pd.DataFrame([{"key": k, "player": k, "club": c, "minutes": float(m), "league": "epl",
                           **{s: float(n) for s in df.COUNTS}} for k, c, m, n in entries])
    return table.assign(season=season)


def test_weights_add_up_to_one():
    assert np.allclose(df.WEIGHTS.sum(axis=1), 1)


def raw_2025(entries):
    base = {"born_": 2000.0, "league": "ENG-Premier League", "pos_": "DF"}
    return pd.DataFrame([{**base, "player": p, "team": t, "Playing Time_Min": m,
                          "minutesPlayed": total, **{c: n for c in df.COLUMNS[2025]}}
                         for p, t, m, total, n in entries])


def test_a_mid_season_signing_is_not_counted_twice():
    # Regression: the 2025-26 file repeats the whole-season count at both of a player's clubs.
    tidy = df.tidy(raw_2025([("Marc G", "Crystal Palace", 1800, 3000, 50),
                             ("Marc G", "Manchester City", 1200, 3000, 50)]), 2025)
    assert tidy.tackles.tolist() == [30, 20] and tidy.tackles.sum() == 50
    assert tidy.club.tolist() == ["Crystal Palace", "Man City"]


def test_rows_without_defensive_numbers_are_dropped():
    raw = raw_2025([("A", "Everton", 900, 900, 5), ("B", "Everton", 5, np.nan, np.nan),
                    ("C", "Everton", 5, 0, 1)])
    assert df.tidy(raw, 2025).player.tolist() == ["A"]
    with pytest.raises(ValueError, match="missing columns: .*tackles"):
        df.tidy(raw.drop(columns="tackles"), 2025)


def test_ratios_compare_a_player_with_his_own_club():
    # Everyone at Busy does twice as much as everyone at Calm; nobody is better than his team.
    team = [(f"{c}{i}", c, 900, n) for c, n in (("Busy", 20), ("Calm", 10)) for i in range(11)]
    position = pd.Series("Centre-back", index=[k for k, *_ in team])
    values = df.rates(df.ratios(rows(team)), position, {2025: 1.0})
    assert np.allclose(values.tackles, 1)
    assert np.allclose(values.aerial_win, 0.5)


def test_small_samples_are_pulled_to_the_average():
    team = [(f"p{i}", "A", 3000, 30) for i in range(10)] + [("cameo", "A", 90, 9)]
    position = pd.Series("Centre-back", index=[k for k, *_ in team])
    raw = df.rates(df.ratios(rows(team)), position, {2025: 1.0}, prior_minutes=0).tackles
    steadied = df.rates(df.ratios(rows(team)), position, {2025: 1.0}).tackles
    assert raw["cameo"] > 8 and steadied["cameo"] < 2


def test_being_dribbled_past_lowers_a_centre_backs_score():
    values = pd.DataFrame(1.0, index=["solid", "beaten"], columns=df.STATS)
    values["evidence_minutes"] = 2000.0
    values.loc["beaten", "dribbled_past"] = 3.0
    result = df.score(values, pd.Series("Centre-back", index=values.index))
    assert result["solid"] > result["beaten"]


def test_profiles_need_the_birth_year_and_an_unambiguous_name():
    players = pd.DataFrame({"key": ["a", "b", "c"], "player": ["Gleison Bremer", "João Silva", "Li Wu"],
                            "born": [1997, 2000, 1999]})
    profiles = pd.DataFrame({"player_id": [1, 2, 3, 4],
                             "player_name": ["Gleison Bremer (1)", "João Silva (2)", "João Silva (3)", "Li Wu (4)"],
                             "date_of_birth": ["1997-03-18", "2000-01-01", "2000-02-02", "1990-01-01"]})
    values = pd.DataFrame({"player_id": [1, 2, 3, 4], "value": [4e7, 2e6, 1e6, 9e6]})
    assert df.match_profiles(players, profiles, values).to_dict() == {"a": 1}


def test_repeatability_only_looks_at_players_who_changed_club():
    both = pd.DataFrame({"position": "Centre-back", "changed_club": [True] * 3 + [False] * 3,
                         "score_then": [1, 2, 3, 1, 2, 3], "score_now": [3, 2, 1, 1, 2, 3]})
    both = pd.concat([both, both.assign(position="Full-back"), both.assign(position="Defensive mid")])
    table = df.repeatability(both, columns=("score",))
    assert table.loc["score", "Centre-back"] == pytest.approx(-1)
    assert table.loc["players", "Centre-back"] == 3


def candidate(**changes):
    return {"player": "ok", "position": "Centre-back", "club": "Lille", "club_now": "Lille",
            "age": 24.0, "value_eur_m": 20.0, "minutes_now": 1000.0, "score": 80.0, **changes}


def test_shortlist_leaves_out_unavailable_players():
    players = pd.DataFrame([candidate(), candidate(player="just moved", club_now="Lyon"),
                            candidate(player="gone", club_now=None),
                            candidate(player="giant", club="Barcelona", club_now="Barcelona"),
                            candidate(player="ours", club="Man Utd", club_now="Man Utd"),
                            candidate(player="old", age=30.0), candidate(player="benched", minutes_now=90.0),
                            candidate(player="no price", value_eur_m=np.nan),
                            candidate(player="no score", score=np.nan)])
    assert df.shortlist(players).player.tolist() == ["ok"]


def test_download_reads_the_right_file_and_refuses_an_unsaved_past_date(monkeypatch, tmp_path):
    monkeypatch.setattr(df.rc, "CACHE", tmp_path)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("other.csv", "x\n1\n")
        z.writestr(df.SOURCES[2024][1], "a\n7\n")
    monkeypatch.setattr(df.ma, "_download", lambda url: archive.getvalue())
    assert df._download(2024, "2020-01-01").a.tolist() == [7]
    with pytest.raises(FileNotFoundError, match="No saved 2026-27 file"):
        df._download(2026, "2020-01-01")
