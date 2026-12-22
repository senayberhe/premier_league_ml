"""Checks for the Manchester United season analysis, run against the real CSV."""
import matplotlib

matplotlib.use("Agg")  # draw charts to files only; no window needed

import pandas as pd
import pytest

from man_utd_analysis import (
    AFTER_ERA, DATA, FERGUSON_ERA, era_summary, load_seasons, plot_trends,
)


@pytest.fixture(scope="module")
def seasons():
    return load_seasons()


def write_csv(tmp_path, frame: pd.DataFrame):
    path = tmp_path / "seasons.csv"
    frame.to_csv(path, index=False)
    return path


def test_real_csv_loads_all_seasons_in_order(seasons):
    assert len(seasons) == 34
    assert seasons["season"].iloc[0] == "1992-93"
    assert seasons["season"].iloc[-1] == "2025-26"
    assert seasons["season_start"].is_monotonic_increasing


def test_42_game_seasons_are_scaled_to_38(seasons):
    row = seasons.set_index("season").loc["1993-94"]
    assert row["played"] == 42
    assert row["points_per_38"] == pytest.approx(92 / 42 * 38)


def test_era_boundary_is_after_2012_13(seasons):
    era = seasons.set_index("season")["era"]
    assert era["2012-13"] == FERGUSON_ERA
    assert era["2013-14"] == AFTER_ERA


def test_era_summary_matches_findings(seasons):
    summary = era_summary(seasons)
    # Chronological order, not alphabetical.
    assert list(summary.index) == [FERGUSON_ERA, AFTER_ERA]
    ferguson, after = summary.loc[FERGUSON_ERA], summary.loc[AFTER_ERA]
    # These are the numbers quoted in man_utd_findings.md.
    assert (ferguson["seasons"], ferguson["titles"], ferguson["top_four"]) == (21, 13, 21)
    assert (after["seasons"], after["titles"], after["top_four"]) == (13, 0, 6)
    assert ferguson["points_per_game"] == pytest.approx(2.163, abs=5e-4)
    assert after["points_per_game"] == pytest.approx(1.745, abs=5e-4)
    assert ferguson["ga_per_game"] == pytest.approx(0.868, abs=5e-4)
    assert after["ga_per_game"] == pytest.approx(1.150, abs=5e-4)


def test_era_summary_with_only_one_era(seasons):
    summary = era_summary(seasons[seasons["era"] == AFTER_ERA])
    assert list(summary.index) == [AFTER_ERA]


def _wrong_points(df):
    df.loc[0, "points"] += 1


def _wrong_played(df):
    df.loc[0, "played"] += 1


def _missing_column(df):
    del df["goals_for"]


def _duplicate_season(df):
    df.loc[1, "season"] = df.loc[0, "season"]


def _empty_value(df):
    df["goals_against"] = df["goals_against"].astype(float)
    df.loc[0, "goals_against"] = None


def _impossible_finish(df):
    df.loc[0, "finish"] = 0


def _finish_below_20_club_table(df):
    # 2025-26 had 20 clubs, so 21st place cannot exist.
    df.loc[df["season"] == "2025-26", "finish"] = 21


def _results_dont_add_up(df):
    df.loc[0, "losses"] += 1


def _negative_goals(df):
    df.loc[0, "goals_for"] = -1


def _decimal_goals(df):
    df["goals_for"] = df["goals_for"].astype(float)
    df.loc[0, "goals_for"] = 67.5


def _long_season_label(df):
    df.loc[df["season"] == "1999-00", "season"] = "1999-2000"


def _season_years_dont_follow(df):
    df.loc[df["season"] == "1999-00", "season"] = "1999-01"


def _missing_middle_season(df):
    # Returns a new table instead of changing df in place.
    return df[df["season"] != "2005-06"]


@pytest.mark.parametrize("corrupt, message", [
    (_wrong_points, "points"),
    (_wrong_played, "played"),
    (_missing_column, "missing columns"),
    (_duplicate_season, "duplicate"),
    (_empty_value, "empty"),
    (_impossible_finish, "finish"),
    (_finish_below_20_club_table, "finish"),
    (_results_dont_add_up, "Wins"),
    (_negative_goals, "negative"),
    (_decimal_goals, "whole numbers"),
    (_long_season_label, "look like"),
    (_season_years_dont_follow, "follow on"),
    (_missing_middle_season, "missing seasons"),
])
def test_bad_data_is_rejected(tmp_path, corrupt, message):
    frame = pd.read_csv(DATA)
    changed = corrupt(frame)
    if changed is not None:
        frame = changed
    with pytest.raises(ValueError, match=message):
        load_seasons(write_csv(tmp_path, frame))


def test_unsorted_csv_is_sorted_on_load(tmp_path):
    frame = pd.read_csv(DATA).iloc[::-1]
    seasons = load_seasons(write_csv(tmp_path, frame))
    assert seasons["season"].iloc[0] == "1992-93"


def test_plot_writes_png(seasons, tmp_path):
    output = tmp_path / "trends.png"
    plot_trends(seasons, output)
    assert output.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
