"""Offline checks for the optional xG, injury, transfer and player-minutes summaries."""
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


def test_missing_columns_are_named():
    with pytest.raises(ValueError, match="minutes"):
        pe.squad_continuity(appearances().drop(columns="minutes"))
