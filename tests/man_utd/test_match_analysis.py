"""Offline checks for the match-level United analysis (no downloads)."""
import itertools

import numpy as np
import pandas as pd
import pytest

import match_analysis as ma

CLUBS = [f"Club {i:02d}" for i in range(1, 20)] + ["Man United"]


def history_csv(season: int, extra_fields_row: int | None = None, rows: int = 380) -> bytes:
    """A football-data style E0.csv for one complete 20-club season."""
    rng = np.random.default_rng(season)
    lines = ["Date,HomeTeam,AwayTeam,FTHG,FTAG,HTHG,HTAG,HS,AS,HST,AST,HY,AY,HR,AR,"
             "B365H,B365D,B365A"]
    start = pd.Timestamp(f"{season}-08-15")
    for k, (home, away) in enumerate(itertools.permutations(CLUBS, 2)):
        hg, ag = rng.poisson(1.5), rng.poisson(1.1)
        date = (start + pd.Timedelta(days=k // 10 * 7)).strftime("%d/%m/%Y")
        line = (f"{date},{home},{away},{hg},{ag},{min(hg, 1)},{min(ag, 1)},12,10,"
                f"{hg + 3},{ag + 3},1,2,0,0,2.0,3.4,3.8")
        if k == extra_fields_row:
            line += ",9.9,9.9,9.9"  # trailing fields beyond the header, as in 2003-04
        lines.append(line)
    return ("\n".join(lines[:rows + 1]) + "\n").encode("latin-1")


def current_csv() -> bytes:
    return ("date,home,away,ft_home,ft_away,ht_home,ht_away,home_shots,away_shots,"
            "home_target,away_target,home_yellow,away_yellow,home_red,away_red\n"
            "2026-08-21,Man Utd,Spurs,2,1,1,0,15,9,6,3,1,2,0,0\n").encode()


@pytest.fixture
def fake_download(monkeypatch):
    calls = []

    def download(url):
        calls.append(url)
        if "results_" in url:
            return current_csv()
        season = 2000 + int(url.split("/")[-2][:2])
        return history_csv(season, extra_fields_row=5 if season == 2003 else None)

    monkeypatch.setattr(ma, "_download", download)
    return calls


def test_load_matches_reads_caches_and_fixes_names(fake_download, tmp_path):
    matches = ma.load_matches(2002, 2004, cache_dir=tmp_path)
    assert matches.groupby("season").size().to_dict() == {2002: 380, 2003: 380, 2004: 1}
    current = matches.loc[matches.season == 2004].iloc[0]
    assert (current.home, current.away) == ("Man United", "Tottenham")  # names fixed
    assert np.isnan(current.odds_h)  # the current-season source has no odds
    first_calls = len(fake_download)
    ma.load_matches(2002, 2004, cache_dir=tmp_path)
    # Completed seasons come from the cache; only the current season is fetched again.
    assert len(fake_download) == first_calls + 1


def test_rows_with_extra_trailing_fields_are_kept(fake_download, tmp_path):
    matches = ma.load_matches(2003, 2004, cache_dir=tmp_path)
    assert (matches.season == 2003).sum() == 380  # the long row was trimmed, not dropped


def test_without_a_current_season_only_completed_seasons_load(fake_download, tmp_path):
    matches = ma.load_matches(ma.CURRENT_SEASON - 2, None, cache_dir=tmp_path)
    assert sorted(matches.season.unique()) == [ma.CURRENT_SEASON - 2, ma.CURRENT_SEASON - 1]
    assert not any("results_" in url for url in fake_download)


def test_incomplete_season_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(ma, "_download", lambda url: history_csv(2010, rows=379))
    with pytest.raises(ValueError, match="incomplete"):
        ma.load_matches(2010, None, cache_dir=tmp_path)


def test_implied_probabilities_remove_the_bookmaker_margin():
    p = ma.implied_probabilities(np.array([2.0, np.nan]), np.array([3.4, 3.0]),
                                 np.array([3.8, 4.0]))
    assert np.isclose(p[0].sum(), 1)
    raw = np.array([1 / 2.0, 1 / 3.4, 1 / 3.8])
    assert np.allclose(p[0], raw / raw.sum())
    assert np.isnan(p[1]).all()


def two_matches():
    return pd.DataFrame({
        "season": [2020, 2020], "date": pd.to_datetime(["2020-09-01", "2020-09-08"]),
        "home": ["Man United", "Liverpool"], "away": ["Liverpool", "Man United"],
        "hg": [2, 1], "ag": [1, 1], "ht_hg": [0, 1], "ht_ag": [1, 0],
        "h_shots": [10, 14], "a_shots": [6, 4], "h_sot": [5, 4], "a_sot": [2, 2],
        "h_yellow": [1, 0], "a_yellow": [2, 3], "h_red": [0, 0], "a_red": [1, 0],
        "odds_h": [2.0, 1.5], "odds_d": [3.5, 4.0], "odds_a": [3.5, 6.0],
    })


def test_team_matches_gives_each_club_its_own_view():
    tm = ma.team_matches(two_matches())
    assert len(tm) == 4
    united = tm.loc[tm.team == "Man United"].set_index("venue")
    assert united.loc["home", "points"] == 3 and united.loc["away", "points"] == 1
    assert united.loc["home", "ht_state"] == "trailing"  # came back from 0-1 at half-time
    assert united.loc["away", "sot"] == 2 and united.loc["away", "sot_against"] == 4
    assert united.big_six_opponent.all()
    probs = united[["p_win", "p_draw", "p_loss"]].to_numpy()
    assert np.allclose(probs.sum(axis=1), 1)
    assert np.allclose(united.market_points, 3 * united.p_win + united.p_draw)


def test_season_rates_come_from_summed_counts():
    seasons = ma.season_table(ma.team_matches(two_matches()))
    united = seasons.set_index("team").loc["Man United"]
    assert united.played == 2 and united.points == 4
    assert np.isclose(united.sot_share, (5 + 2) / (5 + 2 + 2 + 4))
    assert np.isclose(united.conversion, 3 / 7)
    assert np.isclose(united.save_rate, 1 - 2 / 6)
    assert np.isclose(united.pdo, 100 * (3 / 7 + 4 / 6))
    assert united.position == 1  # 4 points beat Liverpool's 1


def test_manager_on_uses_the_manager_in_charge_that_day():
    managers = ma.manager_on(["2013-05-19", "2013-07-01", "2018-12-18", "2018-12-22",
                              "2024-11-10", "2026-12-20"])
    assert list(managers) == ["Ferguson", "Moyes", "Mourinho", "Solskjær",
                              "van Nistelrooy (interim)", "Pochettino"]
    with pytest.raises(ValueError):
        ma.manager_on(["1980-01-01"])


def test_manager_start_dates_are_in_order():
    starts = pd.to_datetime([start for _, start in ma.MANAGERS])
    assert starts.is_monotonic_increasing


def test_game_state_outcome_shares_sum_to_one():
    tm = ma.team_matches(two_matches())
    shares = ma.game_state_outcomes(tm, "team")
    assert np.allclose(shares.sum(axis=1), 1)
    # Trailing at half-time, United won one match and drew the other.
    assert shares.loc[("Man United", "trailing")].to_dict() == {"win": 0.5, "draw": 0.5,
                                                                "loss": 0.0}


def test_persistence_correlates_consecutive_seasons_of_the_same_club():
    seasons = pd.DataFrame({"season": [1, 2, 1, 2, 1, 2], "team": list("AABBCC"),
                            "skill": [1.0, 1.1, 2.0, 2.1, 3.0, 2.9],
                            "luck": [1.0, 3.0, 2.0, 2.0, 3.0, 1.0]})
    result = ma.persistence(seasons, ["skill", "luck"])
    assert result["skill"] > 0.95 and result["luck"] < -0.95


def test_fit_line_and_needed_x_are_inverse():
    x = pd.Series([0.4, 0.5, 0.6, 0.7])
    line = ma.fit_line(x, 4 * x - 0.7)
    assert np.isclose(line["slope"], 4) and np.isclose(line["r2"], 1)
    assert np.isclose(ma.needed_x(line, 2.1), 0.7)


def test_league_relative_rates_remove_season_wide_shifts():
    """A definition change that moves every club's rate by the same amount must not show
    up in the league-relative rate."""
    tm = ma.team_matches(two_matches())
    seasons = ma.season_table(tm)
    shifted_tm = tm.assign(season=2021, sot=tm.sot * 2, sot_against=tm.sot_against * 2)
    shifted = ma.season_table(shifted_tm)
    a = ma.add_league_relative(seasons, tm).set_index("team")
    b = ma.add_league_relative(shifted, shifted_tm).set_index("team")
    assert not np.isclose(a.loc["Man United", "conversion"], b.loc["Man United", "conversion"])
    # Doubling shots on target halves every conversion rate, so the league-relative gap
    # halves too but keeps its sign: comparisons within a season are unchanged.
    assert np.sign(a.loc["Man United", "conversion_vs_league"]) == \
        np.sign(b.loc["Man United", "conversion_vs_league"])


def test_benchmarks_average_by_finishing_position():
    seasons = pd.DataFrame({"position": [1, 2, 3, 4, 8, 12, 20],
                            "sot_share": [0.7, 0.6, 0.6, 0.5, 0.45, 0.45, 0.3]})
    table = ma.benchmarks(seasons, ["sot_share"])
    assert np.isclose(table.loc["Champions", "sot_share"], 0.7)
    assert np.isclose(table.loc["Top four", "sot_share"], 0.6)
    assert np.isclose(table.loc["8th-12th", "sot_share"], 0.45)


def test_season_with_a_club_playing_itself_is_rejected():
    matches = ma._standardize(pd.read_csv(pd.io.common.BytesIO(history_csv(2010))),
                              ma.HISTORY_COLUMNS, 2010, dayfirst=True, format="mixed")
    matches.loc[0, "away"] = matches.loc[0, "home"]
    with pytest.raises(ValueError, match="incomplete"):
        ma.check_season(matches, 2010)


def current_season(rows):
    return pd.DataFrame(rows, columns=["home", "away"])


def test_current_season_check_accepts_a_partial_season():
    ma.check_current_season(current_season([("A", "B"), ("C", "D"), ("B", "A")]), 2026)


@pytest.mark.parametrize("rows", [
    [("A", "B"), ("A", "B")],  # the same fixture twice
    [("A", "A")],              # a club playing itself
])
def test_current_season_check_rejects_impossible_fixtures(rows):
    with pytest.raises(ValueError, match="inconsistent"):
        ma.check_current_season(current_season(rows), 2026)


def test_cache_manifest_records_source_and_hash(fake_download, tmp_path):
    import hashlib
    import json
    ma.load_matches(2002, 2003, cache_dir=tmp_path)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    entry = manifest["E0_0203.csv"]
    assert entry["source_url"].endswith("/0203/E0.csv")
    assert entry["sha256"] == hashlib.sha256((tmp_path / "E0_0203.csv").read_bytes()).hexdigest()
    assert entry["downloaded_at_utc"] is not None


def test_opponents_are_tagged_with_their_finish():
    tm = ma.team_matches(two_matches())
    tagged = ma.tag_opponent_finish(tm, ma.season_table(tm)).set_index(["team", "venue"])
    # United finished 1st and Liverpool 2nd, so each played a top-six finisher.
    assert tagged.loc[("Liverpool", "away"), "opponent_position"] == 1
    assert tagged.top_six_finisher.all()


def test_untagged_opponents_are_an_error():
    tm = ma.team_matches(two_matches())
    seasons = ma.season_table(tm)
    with pytest.raises(ValueError, match="no season position"):
        ma.tag_opponent_finish(tm, seasons[seasons.team != "Liverpool"])


def line_data(noise=0.0):
    rng = np.random.default_rng(0)
    rows = []
    for season in range(2013, 2023):
        share = rng.uniform(0.3, 0.7, 20)
        rows.append(pd.DataFrame({"season": season, "sot_share": share,
                                  "ppg": 4 * share - 0.7 + rng.normal(0, noise, 20)}))
    return pd.concat(rows, ignore_index=True)


def test_bootstrap_interval_contains_the_true_slope():
    low, high = ma.bootstrap_slope_by_season(line_data(noise=0.2), "sot_share", n_boot=300)
    assert low < 4 < high and high - low < 1


def test_bootstrap_needs_several_seasons():
    with pytest.raises(ValueError, match="two seasons"):
        ma.bootstrap_slope_by_season(line_data().query("season == 2013"), "sot_share")
    with pytest.raises(ValueError, match="positive"):
        ma.bootstrap_slope_by_season(line_data(), "sot_share", n_boot=0)


def test_temporal_holdout_scores_only_later_seasons():
    result = ma.temporal_holdout(line_data(), "sot_share", train_start=2013, train_end=2017)
    assert (result["train_seasons"], result["test_seasons"]) == (5, 5)
    assert result["test_team_seasons"] == 100
    assert np.isclose(result["test_r2"], 1) and result["test_mae"] < 1e-9 < result["baseline_mae"]
    with pytest.raises(ValueError, match="empty"):
        ma.temporal_holdout(line_data(), "sot_share", train_end=2030)


def test_downloads_send_a_generic_user_agent(monkeypatch):
    """Python's default user agent is throttled by some hosts until the download times out."""
    seen = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b"data"

    def fake_urlopen(request, timeout):
        seen["agent"] = request.get_header("User-agent")
        return Response()

    monkeypatch.setattr(ma.urllib.request, "urlopen", fake_urlopen)
    assert ma._download("https://example.com/file.csv") == b"data"
    assert seen["agent"] == ma.USER_AGENT and "urllib" not in seen["agent"].lower()
