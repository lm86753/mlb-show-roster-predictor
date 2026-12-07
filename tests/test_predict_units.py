"""Unit tests for live prediction helpers and the update schedule."""

from datetime import date

import pandas as pd
import pytest

from src.models.predict import DISPLAY_STATS, attribute_records, stat_records, update_schedule


def _change(game_year, update_id, update_date, card_uuid, **kw):
    from src.db import AttributeChange

    base = dict(
        game_year=game_year, update_id=update_id, update_date=update_date,
        card_uuid=card_uuid, player_name="P", attribute_name="contact_left",
        delta=0, rating_before=70, rating_after=70,
    )
    base.update(kw)
    return AttributeChange(**base)


@pytest.fixture
def sched_db(tmp_path, monkeypatch):
    import src.db as db

    monkeypatch.setattr(db, "DB_PATH", tmp_path / "sched.db")
    db.init_db.cache_clear()
    # A 2-card update counts as "major" in fixtures; real data uses 100.
    monkeypatch.setattr("src.config.MAJOR_UPDATE_MIN_CARDS", 2)
    Session = db.init_db()
    yield Session
    db.init_db.cache_clear()


def test_update_schedule_empty(sched_db):
    status = update_schedule(today=date(2026, 6, 10))
    assert status["latest"] is None
    assert status["days_since"] is None
    assert status["is_update_today"] is False
    assert status["last_attribute_update"] is None
    assert status["next_expected"] is None
    assert status["days_until"] is None


def test_update_schedule_distinguishes_major_from_minor(sched_db):
    with sched_db() as session:
        session.add_all([
            # major: 2 distinct cards
            _change(26, 1, "2026-04-15", "c1"),
            _change(26, 1, "2026-04-15", "c2"),
            # major: 35 days later
            _change(26, 2, "2026-05-20", "c1"),
            _change(26, 2, "2026-05-20", "c2"),
            # minor: only 1 card (injury/role update)
            _change(26, 3, "2026-06-01", "c3"),
        ])
        session.commit()

    status = update_schedule(today=date(2026, 6, 10))
    assert status["latest"] == "2026-06-01"          # any update counts as "latest"
    assert status["days_since"] == 9
    assert status["last_attribute_update"] == "2026-05-20"  # last *major*
    assert status["cadence_days"] == 35
    assert status["next_expected"] == "2026-06-24"   # May 20 + 35 days
    assert status["days_until"] == 14
    assert status["is_update_today"] is False


def test_update_schedule_update_today(sched_db):
    with sched_db() as session:
        session.add(_change(26, 1, "2026-06-10", "c1"))
        session.commit()
    status = update_schedule(today=date(2026, 6, 10))
    assert status["is_update_today"] is True


def test_update_schedule_catches_up_missed_updates(sched_db):
    with sched_db() as session:
        session.add_all([
            _change(26, 1, "2026-01-10", "c1"),
            _change(26, 1, "2026-01-10", "c2"),
        ])
        session.commit()
    status = update_schedule(today=date(2026, 6, 10))
    # Only one major → default 35-day cadence, rolled forward past today.
    assert status["cadence_days"] == 35
    assert status["next_expected"] == "2026-07-04"
    assert status["days_until"] == 24


def _stat_row(card, group, is_pitcher, **vals):
    row = {"card_uuid": card, "group": group, "is_pitcher_card": is_pitcher}
    for window in ("ytd", "30d", "prev"):
        for key in DISPLAY_STATS[group]:
            row[f"{window}_{key}"] = vals.get(f"{window}_{key}")
    return row


def test_stat_records_picks_the_cards_own_group():
    live = pd.DataFrame([
        _stat_row("H1", "hitting", 0, ytd_pa=500, ytd_avg=0.28512, **{"30d_avg": float("nan")}, prev_avg=0.26),
        _stat_row("P1", "hitting", 1, ytd_pa=10),                       # stray hitting row
        _stat_row("P1", "pitching", 1, ytd_bf=200, ytd_era=3.5, **{"30d_era": 4.25}),
        _stat_row("T1", "hitting", 1, ytd_pa=99),                       # two-way pitcher
        _stat_row("T1", "pitching", 1, ytd_bf=100, ytd_whip=1.2),
    ])
    out = stat_records(live)
    assert set(out) == {"H1", "P1", "T1"}
    assert out["H1"]["group"] == "hitting"
    assert out["H1"]["season"]["avg"] == 0.2851      # rounded to 4 decimals
    assert out["H1"]["last30"]["avg"] is None        # NaN → None
    assert out["H1"]["last_season"]["avg"] == 0.26
    assert out["P1"]["group"] == "pitching"          # stray hitting row ignored
    assert out["P1"]["season"]["bf"] == 200
    assert out["P1"]["last30"]["era"] == 4.25
    assert out["T1"]["group"] == "pitching"          # two-way cards show pitching


def _attr_row(card, attr, before, ens, proj, gap, lo, hi, p_up, p_down, last=0):
    return {
        "card_uuid": card, "attr": attr, "rating_before": before, "ens": ens,
        "proj": proj, "gap": gap, "lo": lo, "hi": hi, "p_up": p_up, "p_down": p_down,
        "last_delta": last,
    }


def test_attribute_records_rounding_and_none():
    attrs = pd.DataFrame([
        _attr_row("C1", "contact_left", 70, 1.4, 71.4, 1.4, 0.2, 2.6, 0.4, 0.1, last=2),
        _attr_row("C1", "speed", 60, -0.3, float("nan"), float("nan"), -1.5, 0.9, 0.1, 0.2),
        _attr_row("C2", "contact_left", 80, 0.0, 80.0, 0.0, -0.5, 0.5, 0.05, 0.05),
    ])
    recs = attribute_records(attrs, "C1")
    assert len(recs) == 2

    r0 = recs[0]
    assert r0["attribute_name"] == "contact_left"
    assert r0["projected_rating"] == 71            # 70 + 1.4 → 71.4 → 71
    assert r0["predicted_delta"] == 1.4
    assert r0["stat_projection"] == 71.4
    assert r0["gap"] == 1.4
    assert r0["change_prob"] == pytest.approx(0.5)
    assert r0["last_delta"] == 2

    r1 = recs[1]
    assert r1["projected_rating"] == 60            # 60 - 0.3 → 59.7 → 60
    assert r1["stat_projection"] is None           # NaN proj → None
    assert r1["gap"] is None

    assert attribute_records(attrs, "MISSING") == []