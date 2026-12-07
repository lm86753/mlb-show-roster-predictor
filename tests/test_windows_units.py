"""Unit tests for point-in-time stat windows and rate aggregation."""

import pytest

from src.features.windows import (
    HIT_STAB_PA,
    _hit_rates,
    _pit_rates,
    _stabilize,
    aggregate_hitting,
    aggregate_pitching,
    season_totals_to_window,
    windows_as_of,
)

HIT_GAMES = [
    {"date": "2026-06-01", "stat": {"atBats": 4, "hits": 2, "baseOnBalls": 1, "strikeOuts": 1,
                                     "homeRuns": 1, "totalBases": 6, "hitByPitch": 1,
                                     "sacFlies": 0, "plateAppearances": 6}},
    {"date": "2026-06-02", "stat": {"atBats": 3, "hits": 1, "baseOnBalls": 0, "strikeOuts": 2,
                                     "homeRuns": 0, "totalBases": 2, "hitByPitch": 0,
                                     "sacFlies": 1, "plateAppearances": 4}},
]

PIT_GAMES = [
    {"date": "2026-06-01", "stat": {"inningsPitched": "6.1", "battersFaced": 26, "strikeOuts": 8,
                                     "baseOnBalls": 2, "homeRuns": 1, "hits": 5, "earnedRuns": 2,
                                     "gamesStarted": 1}},
    {"date": "2026-06-02", "stat": {"inningsPitched": "2", "battersFaced": 8, "strikeOuts": 3,
                                     "baseOnBalls": 1, "homeRuns": 0, "hits": 2, "earnedRuns": 1,
                                     "gamesStarted": 0}},
]


def test_aggregate_hitting_rates():
    w = aggregate_hitting(HIT_GAMES)
    assert w["g"] == 2
    assert w["pa"] == 10                     # 6 + 4 plate appearances
    assert w["avg"] == pytest.approx(3 / 7)
    assert w["slg"] == pytest.approx(8 / 7)
    assert w["obp"] == pytest.approx(5 / 10)  # (h + bb + hbp) / (ab + bb + hbp + sf)
    assert w["iso"] == pytest.approx(8 / 7 - 3 / 7)
    assert w["k_pct"] == pytest.approx(3 / 10)
    assert w["bb_pct"] == pytest.approx(1 / 10)
    assert w["hr_pct"] == pytest.approx(1 / 10)


def test_aggregate_hitting_pa_fallback():
    games = []
    for g in HIT_GAMES:
        stat = dict(g["stat"])
        stat.pop("plateAppearances")
        games.append({"date": g["date"], "stat": stat})
    w = aggregate_hitting(games)
    # pa = ab + bb + hbp + sf = 7 + 1 + 1 + 1 = 10
    assert w["pa"] == 10


def test_aggregate_hitting_empty():
    w = aggregate_hitting([])
    assert w["g"] == 0 and w["pa"] == 0
    assert w["avg"] is None and w["k_pct"] is None


def test_aggregate_pitching_rates():
    w = aggregate_pitching(PIT_GAMES)
    ip = 8 + 1 / 3                          # "6.1" + "2" → 6⅓ + 2 innings
    assert w["g"] == 2
    assert w["ip"] == pytest.approx(ip)
    assert w["bf"] == 34
    assert w["era"] == pytest.approx(3 * 9 / ip)
    assert w["whip"] == pytest.approx((3 + 7) / ip)
    assert w["k_pct"] == pytest.approx(11 / 34)
    assert w["bb_pct"] == pytest.approx(3 / 34)
    assert w["hr_pct"] == pytest.approx(1 / 34)
    assert w["h_pct"] == pytest.approx(7 / 34)
    assert w["ip_per_g"] == pytest.approx(ip / 2)
    assert w["gs_share"] == pytest.approx(0.5)


def test_stabilize_regresses_toward_prior_season():
    ytd = {"pa": 50, "avg": 0.300}
    prev = {"avg": 0.250}
    stab = _stabilize(ytd, prev, "hitting")
    expected = (0.300 * 50 + 0.250 * HIT_STAB_PA) / (50 + HIT_STAB_PA)
    assert stab["avg"] == pytest.approx(expected)
    assert stab["pa"] == 50


def test_stabilize_missing_values_fall_back():
    stab = _stabilize({"pa": 100, "avg": None}, {"avg": 0.250}, "hitting")
    assert stab["avg"] == 0.250          # no YTD data → prior season
    stab = _stabilize({"pa": 100, "avg": 0.300}, {}, "hitting")
    assert stab["avg"] == 0.300          # no prior season → YTD
    stab = _stabilize({"pa": 0, "avg": 0.300}, {"avg": 0.250}, "hitting")
    assert stab["avg"] == pytest.approx(0.250)  # zero sample → fully prior


def test_stabilize_uses_bf_for_pitching():
    stab = _stabilize({"bf": 170, "k_pct": 0.30}, {"k_pct": 0.25}, "pitching")
    expected = (0.30 * 170 + 0.25 * 170) / 340
    assert stab["k_pct"] == pytest.approx(expected)


def test_season_totals_to_window_hitting():
    stats = {"gamesPlayed": 160, "plateAppearances": 700, "atBats": 600, "hits": 180,
             "baseOnBalls": 80, "strikeOuts": 150, "homeRuns": 30, "totalBases": 320,
             "hitByPitch": 10, "sacFlies": 5}
    w = season_totals_to_window(stats, "hitting")
    assert w["g"] == 160 and w["pa"] == 700
    assert w["avg"] == pytest.approx(180 / 600)


def test_season_totals_to_window_pitching():
    stats = {"gamesPitched": 30, "inningsPitched": "102.2", "battersFaced": 420,
             "strikeOuts": 120, "baseOnBalls": 30, "homeRuns": 10, "hits": 90,
             "earnedRuns": 40, "gamesStarted": 28}
    w = season_totals_to_window(stats, "pitching")
    assert w["g"] == 30
    assert w["ip"] == pytest.approx(102 + 2 / 3)
    assert w["era"] == pytest.approx(40 * 9 / (102 + 2 / 3))


def test_season_totals_empty():
    assert season_totals_to_window({}, "hitting") == {}
    assert season_totals_to_window(None, "pitching") == {}


def test_windows_as_of_respects_cutoff_and_prev():
    games = HIT_GAMES + [{"date": "2026-06-10", "stat": {"atBats": 5, "hits": 5, "plateAppearances": 5}}]
    prev = {"avg": 0.250, "pa": 600}
    w = windows_as_of(games, "2026-06-10", "hitting", prev)
    # Only games strictly before the cutoff count.
    assert w["ytd"]["g"] == 2
    assert w["ytd"]["pa"] == 10
    assert w["prev"] == prev
    assert w["stab"]["pa"] == 10
    # 7d window starts June 3 → the June 1-2 games fall outside it.
    assert w["7d"]["g"] == 0
    assert w["30d"]["g"] == 2


def test_windows_as_of_empty_games():
    w = windows_as_of([], "2026-06-10", "hitting")
    assert w["ytd"]["g"] == 0
    assert w["ytd"]["avg"] is None
    assert w["stab"]["pa"] == 0


def test_hit_rates_and_pit_rates_zero_denominators():
    h = _hit_rates(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    assert h["avg"] is None and h["obp"] is None and h["iso"] is None
    p = _pit_rates(0, 0.0, 0, 0, 0, 0, 0, 0, 0)
    assert p["era"] is None and p["whip"] is None and p["k_pct"] is None