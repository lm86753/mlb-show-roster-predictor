"""Unit tests for the training/prediction math in src.models.train.

These cover the distribution helpers, calibration layer and scoring pipeline
without fitting any model — fast and deterministic.
"""

import numpy as np
import pandas as pd
import pytest

from src.models.train import (
    OVR_MOVES,
    Calibration,
    _cap_at_99,
    _json_safe,
    _move_quantile,
    _normal_move_probs,
    _ovr_features,
    _silver_to_gold_metrics,
    _tier_up,
    last_update_review,
    player_frame,
    reliability_table,
    score_players,
    score_rows,
    summarize,
)


# ── move distribution helpers ────────────────────────────────────────────────

def test_normal_move_probs_is_a_distribution():
    mu = np.array([0.0, 2.0, -1.5])
    probs = _normal_move_probs(mu, sd=1.0)
    assert probs.shape == (3, len(OVR_MOVES))
    assert (probs >= -1e-12).all()
    assert np.allclose(probs.sum(axis=1), 1.0)
    # The mode sits at the rounded mean.
    assert OVR_MOVES[int(np.argmax(probs[1]))] == 2


def test_normal_move_probs_far_mean_falls_back_to_nearest_move():
    """Regression: a mean outside ±4 made every bucket ~0 and the divide
    produced NaN, poisoning every downstream probability."""
    mu = np.array([50.0, -50.0, np.nan])
    probs = _normal_move_probs(mu, sd=1.0)
    assert not np.isnan(probs).any()
    assert (probs >= 0).all()
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert OVR_MOVES[int(np.argmax(probs[0]))] == 4    # clamped to the top move
    assert OVR_MOVES[int(np.argmax(probs[1]))] == -4   # clamped to the bottom
    assert OVR_MOVES[int(np.argmax(probs[2]))] == 0    # NaN mean → neutral


def test_cap_at_99_folds_upward_mass_onto_the_cap():
    # Regression guard: OVR 99 has nowhere to go up; all upward mass must land
    # on "no change" (index of move 0).
    probs = np.zeros((1, len(OVR_MOVES)))
    probs[0, OVR_MOVES.index(4)] = 1.0
    capped = _cap_at_99(np.array([99]), probs)
    assert capped[0, OVR_MOVES.index(0)] == pytest.approx(1.0)
    assert capped.sum() == pytest.approx(1.0)


def test_cap_at_99_partial_fold():
    # OVR 97: +3 and +4 are impossible, +2 lands exactly on 99.
    probs = np.zeros((1, len(OVR_MOVES)))
    probs[0, OVR_MOVES.index(3)] = 0.5
    probs[0, OVR_MOVES.index(4)] = 0.5
    capped = _cap_at_99(np.array([97]), probs)
    assert capped[0, OVR_MOVES.index(2)] == pytest.approx(1.0)
    assert capped.sum() == pytest.approx(1.0)


def test_cap_at_99_leaves_roomy_cards_alone():
    probs = _normal_move_probs(np.array([80.0]), sd=1.0)
    assert np.allclose(_cap_at_99(np.array([80]), probs), probs)


def test_move_quantile_extremes():
    flat = np.zeros((1, len(OVR_MOVES)))
    flat[0, OVR_MOVES.index(0)] = 1.0
    for q in (0.1, 0.5, 0.9):
        assert _move_quantile(flat, q)[0] == 0

    all_down = np.zeros((1, len(OVR_MOVES)))
    all_down[0, 0] = 1.0
    assert _move_quantile(all_down, 0.9)[0] == OVR_MOVES[0]

    all_up = np.zeros((1, len(OVR_MOVES)))
    all_up[0, -1] = 1.0
    assert _move_quantile(all_up, 0.1)[0] == OVR_MOVES[-1]


def test_ovr_features_layout():
    feats = _ovr_features(np.array([1.0, -2.0]), np.array([85, 99]))
    assert feats.shape == (2, 5)
    assert feats[0].tolist() == [1.0, 1.0, 1.0, 85, False]
    assert feats[1].tolist() == [-2.0, 2.0, 0.0, 99, True]


# ── calibration layer ────────────────────────────────────────────────────────

def test_calibration_interval_without_buckets_is_plus_minus_four():
    cal = Calibration()
    pred = pd.Series([1.0, -2.0], index=[0, 1])
    lo, hi = cal.interval(pred)
    assert lo.tolist() == [-3.0, -6.0]
    assert hi.tolist() == [5.0, 2.0]


def test_calibration_interval_buckets():
    cal = Calibration(intervals=[
        {"max_abs": 0.5, "lo": -0.1, "hi": 0.1},
        {"max_abs": 99.0, "lo": -2.0, "hi": 2.0},
    ])
    pred = pd.Series([0.3, 1.0, 50.0, float("nan")], index=[0, 1, 2, 3])
    lo, hi = cal.interval(pred)
    assert lo[0] == pytest.approx(0.2) and hi[0] == pytest.approx(0.4)   # small bucket
    assert lo[1] == pytest.approx(-1.0) and hi[1] == pytest.approx(3.0)  # wide bucket
    assert lo[2] == pytest.approx(48.0) and hi[2] == pytest.approx(52.0)
    assert np.isnan(lo[3]) and np.isnan(hi[3])  # NaN stays NaN


def test_calibration_ensemble_weights():
    cal = Calibration(weights={"s_gap": 0.5, "s_gbm": 1.0, "s_analog": 0.25, "intercept": 0.1})
    sig = pd.DataFrame([{"s_gap": 2.0, "s_gbm": 1.0, "s_analog": -0.4}])
    # 0.1 + (2.0*0.5) + (1.0*1.0) + (-0.4*0.25) = 2.0
    assert cal.ensemble(sig)[0] == pytest.approx(2.0)


def test_ovr_move_probs_falls_back_without_clf():
    cal = Calibration()
    probs = cal.ovr_move_probs(np.array([0.0]), np.array([80]))
    assert probs.shape == (1, len(OVR_MOVES))
    assert probs.sum() == pytest.approx(1.0)


def test_ovr_mean_uses_learned_coefficients():
    cal = Calibration(ovr_coef={"contact_left": 0.5, "power_left": -0.25}, ovr_intercept=0.1)
    pivot = pd.DataFrame(
        {"contact_left": [2.0, np.nan], "power_left": [1.0, 4.0]},
        index=[("A", "2026-06-01"), ("B", "2026-06-01")],
    )
    mu = cal.ovr_mean(pivot)
    assert mu.iloc[0] == pytest.approx(0.1 + 1.0 - 0.25)
    assert mu.iloc[1] == pytest.approx(0.1 + 0.0 - 1.0)  # NaN attr treated as 0


# ── scoring pipeline ─────────────────────────────────────────────────────────

def _feature_rows():
    rows = []
    for card, ovr in (("A", 80), ("B", 78)):
        rows.append({
            "card_uuid": card, "as_of": "2026-06-01", "attr": "contact_left",
            "is_pitcher_card": 0, "group": "hitting", "ovr_before": ovr,
        })
    return pd.DataFrame(rows)


def _signal_rows():
    """What GroupModel.predict would return for _feature_rows()."""
    return pd.DataFrame({"s_gap": [0.0, 0.0], "s_gbm": [1.5, -0.5], "s_analog": [0.0, 0.0]})


def test_score_rows_joins_signals_and_ensemble():
    cal = Calibration()  # default: s_gbm weight 1.0
    out = score_rows(_feature_rows(), _signal_rows(), cal)
    assert "ens" in out and "lo" in out and "hi" in out
    assert out["ens"].tolist() == [1.5, -0.5]


def test_score_players_end_to_end():
    scored = score_rows(_feature_rows(), _signal_rows(), Calibration())
    cal = Calibration(ovr_coef={"contact_left": 1.0})
    players = score_players(scored, {"hitting": cal})
    assert len(players) == 2
    for _, row in players.iterrows():
        # move_probs are rounded to 4 decimals, so allow rounding slack.
        assert sum(row["move_probs"]) == pytest.approx(1.0, abs=1e-3)
        assert row["upgrade_probability"] + row["downgrade_probability"] + row["p_no_change"] <= 1.0 + 1e-9
    assert players["mu"].min() < players["mu"].max()


def test_score_players_empty_when_no_group_matches():
    scored = score_rows(_feature_rows(), _signal_rows(), Calibration())
    assert score_players(scored, {"pitching": Calibration()}).empty


def test_player_frame_splits_by_group():
    rows = pd.DataFrame([
        {"card_uuid": "A", "as_of": "2026-06-01", "attr": "contact_left", "ens": 1.0,
         "is_pitcher_card": 0, "ovr_before": 80, "ovr_after": 81},
        {"card_uuid": "A", "as_of": "2026-06-01", "attr": "power_left", "ens": 2.0,
         "is_pitcher_card": 0, "ovr_before": 80, "ovr_after": 81},
        {"card_uuid": "P", "as_of": "2026-06-01", "attr": "stamina", "ens": -1.0,
         "is_pitcher_card": 1, "ovr_before": 70, "ovr_after": 70},
    ])
    pivot, players = player_frame(rows, "hitting")
    assert list(pivot.index) == [("A", "2026-06-01")]
    assert pivot.loc[("A", "2026-06-01"), "contact_left"] == 1.0
    assert players.loc[("A", "2026-06-01"), "ovr_delta"] == 1.0

    pivot_p, _ = player_frame(rows, "pitching")
    assert list(pivot_p.index) == [("P", "2026-06-01")]


# ── metrics helpers ──────────────────────────────────────────────────────────

def test_tier_up_flags_floor_crossings():
    players = pd.DataFrame({
        "ovr_before": [79, 84, 80, 74],
        "ovr_after": [80, 85, 79, 75],
    })
    assert _tier_up(players).tolist() == [1.0, 1.0, 0.0, 1.0]


def test_silver_to_gold_metrics_without_silver_cards():
    players = pd.DataFrame({"ovr_before": [90, 95], "ovr_after": [90, 96]})
    assert _silver_to_gold_metrics(players, pd.Series([0, 0])) == {"s2g_n": 0}


def test_reliability_table_empty():
    assert reliability_table(pd.Series([], dtype=float), pd.Series([], dtype=float)) == []


def test_summarize_averages_folds_and_skips_none():
    folds = [
        {"train_updates": 0, "m": 99.0},                 # first fold excluded
        {"train_updates": 1, "m": 1.0, "opt": None},
        {"train_updates": 2, "m": 3.0, "opt": 2.0},
    ]
    s = summarize(folds)
    assert s["m"] == 2.0
    assert s["opt"] == 2.0
    assert "train_updates" not in s


def test_json_safe_normalizes_numpy_and_nan():
    out = _json_safe({
        "nan": float("nan"), "inf": float("inf"),
        "np_int": np.int64(3), "np_float": np.float32(2.5),
        "list": [1.0, np.float64(0.5)], "float": 1.5, "str": "x",
    })
    assert out["nan"] is None
    assert out["inf"] is None
    assert out["np_int"] == 3 and isinstance(out["np_int"], int)
    assert out["np_float"] == 2.5
    assert out["list"] == [1.0, 0.5]
    assert out["float"] == 1.5


def test_last_update_review_empty_frame():
    assert last_update_review(pd.DataFrame(), pd.DataFrame()) == {}