"""Cross-language equivalence: the Rust read-path CLI (rust/) must produce
byte-semantically identical JSON to the Python FastAPI backend for the same
database.

Runs the real FastAPI app (TestClient) and the compiled `roster` binary
against one seeded fixture DB and compares every shared endpoint.

Skipped automatically when the Rust CLI hasn't been built:
    cargo build --manifest-path rust/Cargo.toml
or set ROSTER_BIN to the binary path. CI (.github/workflows/rust.yml) builds
it first and runs this suite with ROSTER_BIN set.
"""

import json
import os
import sqlite3
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _roster_bin() -> Path | None:
    env = os.environ.get("ROSTER_BIN")
    if env:
        p = Path(env)
        return p if p.exists() else None
    for cand in (
        PROJECT_ROOT / "rust" / "target" / "debug" / "roster.exe",
        PROJECT_ROOT / "rust" / "target" / "debug" / "roster",
    ):
        if cand.exists():
            return cand
    return None


BIN = _roster_bin()

pytestmark = pytest.mark.skipif(
    BIN is None,
    reason="Rust CLI not built (cargo build --manifest-path rust/Cargo.toml)",
)

SUMMARY_JSON = json.dumps({
    "trained_on": ["2026-05-20"],
    "summary": {"attr_mae": 0.42},
    "folds": [{"test_update": "2026-05-20"}],
    "ovr_weights": {"hitting": {"contact_left": 0.3}},
    "stat_cutoff_days": 3,
    "last_update_review": {},
    "by_attribute": {},
    "calibration": {},
})

PRED_INSERTS = """
INSERT INTO predictions (card_uuid, player_name, mlb_player_id, current_ovr, current_rarity,
  predicted_ovr_delta, ovr_delta_sd, upgrade_probability, downgrade_probability,
  tier_jump_probability, tier_down_probability, gold_probability, diamond_probability,
  ovr_move_probs_json, sample_size_ok, avg_gap, direction_consensus, investment_score,
  expected_value_per_card, roi_pct, created_at, attributes_json, stats_json)
VALUES
 ('u1','Shohei Ohtani',123,99,'Diamond',0.5,1.0,0.4,0.1,0.2,0.05,0.0,1.0,
  '[0.1,0.1,0.1,0.1,0.2,0.2,0.1,0.05,0.05]',1,1.25,0.3,30.0,250.0,2.5,
  '2026-10-08 02:37:31.000000',
  '[{"attribute_name":"contact_left","predicted_delta":1.0}]',
  '{"group":"hitting","season":{"avg":0.28}}'),
 ('u2','Null Prob Player',NULL,79,'Silver',NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL,
  NULL,0,NULL,NULL,NULL,NULL,NULL,'2026-10-08 02:37:31.123456',NULL,NULL),
 ('u3','Colt Young',321,84,'Gold',0.25,0.8,0.55,0.05,0.3,0.0,0.0,0.0,
  '[]',1,0.5,0.5,50.0,400.0,10.0,'2026-10-08 02:37:31.000000','[]','{}');
"""

SNAPSHOT_INSERTS = """
INSERT INTO card_snapshots (game_year, card_uuid, player_name, team, position, ovr, rarity, series, is_hitter, mlb_player_id)
VALUES (26,'u1','Shohei Ohtani','LAD','DH',99,'Diamond','Live',1,123),
       (26,'u3','Colt Young','BAL','RF',84,'Gold','Live',1,321);
"""


def _seed_changes(db_path: Path) -> None:
    today = date.today()
    rows = [
        # (update_id, update_name, update_date, card, attr, before, after, delta, ovr_b, ovr_a, mlb_id)
        (10, "May 1, 2026", "2026-05-01", "u1", "SPD", 70, 71, 1, 98, 98, None),
        (11, "June 1, 2026", "2026-06-01", "u1", "CLTCH", 70, 68, -2, 99, 98, None),
        (12, "July 1, 2026", "2026-07-01", "u1", "K/9 R", 80, 83, 3, 99, 99, None),
        (12, "July 1, 2026", "2026-07-01", "u3", "VEL", 95, 94, -1, 90, 90, None),
    ]
    for i in range(1, 8):  # trend: 7 changes to one attribute (caps at 5)
        rows.append((i, f"U{i}", f"2026-{i:02d}-15", f"t{i}", "contact_left",
                     70, 70 + i, 1, None, None, 55))
    for i in range(1, 3):  # trend: 2 changes to SPD (normalizes to speed)
        rows.append((100 + i, f"S{i}", f"2026-08-{i:02d}-01", f"s{i}", "SPD",
                     60, 61, 1, None, None, 55))
    # schedule: two majors 35 days apart (100+ distinct cards each) + one minor
    major1 = (today - timedelta(days=70)).isoformat()
    major2 = (today - timedelta(days=35)).isoformat()
    minor = (today - timedelta(days=10)).isoformat()
    for uid, when, prefix, n in ((1, major1, "m1", 100), (2, major2, "m2", 100), (3, minor, "mn", 1)):
        for i in range(n):
            rows.append((uid, f"Update {when}", when, f"{prefix}_{i}", "contact_left",
                         70, 70, 0, None, None, None))

    conn = sqlite3.connect(str(db_path))
    conn.executemany(
        "INSERT INTO attribute_changes (game_year, update_id, update_name, update_date, "
        "card_uuid, player_name, attribute_name, rating_before, rating_after, delta, "
        "ovr_before, ovr_after, mlb_player_id) VALUES (26, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [(r[0], r[1], r[2], r[3], "P", r[4], r[5], r[6], r[7], r[8], r[9], r[10])
         for r in rows],
    )
    conn.commit()
    conn.close()


class Env:
    def __init__(self, client, db_path: Path, root: Path):
        self.client = client
        self.db_path = db_path
        self.root = root

    def rust(self, *args: str):
        out = subprocess.run(
            [str(BIN), "--db", str(self.db_path), "--root", str(self.root), *args],
            capture_output=True, text=True,
        )
        assert out.returncode == 0, f"roster {' '.join(args)} failed: {out.stderr}"
        return json.loads(out.stdout)

    def same(self, label: str, py_json, *rust_args: str):
        rs = self.rust(*rust_args)
        assert py_json == rs, f"{label} mismatch:\npython={json.dumps(py_json)[:2000]}\nrust={json.dumps(rs)[:2000]}"


@pytest.fixture(scope="module")
def eq_env(tmp_path_factory):
    import src.db as db
    import src.api.main as main
    import src.models.train as train_mod
    from fastapi.testclient import TestClient

    root = tmp_path_factory.mktemp("eq_root")
    db_path = tmp_path_factory.mktemp("eq_db") / "eq.db"
    summary = root / "data" / "models" / "backtest_summary.json"
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(SUMMARY_JSON, encoding="utf-8")

    mp = pytest.MonkeyPatch()
    mp.setattr(db, "DB_PATH", db_path)
    db.init_db.cache_clear()
    db.init_db()  # creates the full ORM schema
    conn = sqlite3.connect(str(db_path))
    conn.executescript(PRED_INSERTS)
    conn.executescript(SNAPSHOT_INSERTS)
    conn.close()
    _seed_changes(db_path)

    mp.setattr(main, "STATIC_PREDICTIONS_PATH", root / "data" / "no_static.json")
    main._static_predictions.cache_clear()
    mp.setattr(train_mod, "SUMMARY_PATH", summary)

    yield Env(TestClient(main.app), db_path, root)

    mp.undo()
    db.init_db.cache_clear()
    main._static_predictions.cache_clear()


def test_dashboard_equivalence(eq_env):
    eq_env.same("dashboard", eq_env.client.get("/dashboard").json(), "dashboard")


def test_predictions_default_equivalence(eq_env):
    eq_env.same("predictions", eq_env.client.get("/predictions").json(), "predictions")


def test_predictions_sort_limit_equivalence(eq_env):
    eq_env.same(
        "predictions sorted",
        eq_env.client.get("/predictions", params={"limit": 2, "sort": "upgrade_probability"}).json(),
        "predictions", "--limit", "2", "--sort", "upgrade_probability",
    )


def test_player_search_equivalence(eq_env):
    eq_env.same("player-search", eq_env.client.get("/player-search", params={"q": "oht"}).json(),
                "search", "oht")


def test_player_detail_equivalence(eq_env):
    eq_env.same("player u1", eq_env.client.get("/player/u1").json(), "player", "u1")
    eq_env.same("player u2 (nulls)", eq_env.client.get("/player/u2").json(), "player", "u2")


def test_player_history_equivalence(eq_env):
    eq_env.same("player-history", eq_env.client.get("/player-history/u1").json(), "history", "u1")


def test_player_trend_equivalence(eq_env):
    eq_env.same("player-trend", eq_env.client.get("/player-trend/55").json(), "trend", "55")


def test_history_changes_equivalence(eq_env):
    eq_env.same("history/changes", eq_env.client.get("/history/changes", params={"limit": 1000}).json(),
                "changes", "--limit", "1000")


def test_update_status_equivalence(eq_env):
    eq_env.same("update-status", eq_env.client.get("/update-status").json(), "status")


def test_accuracy_equivalence(eq_env):
    eq_env.same("accuracy", eq_env.client.get("/accuracy").json(), "accuracy")