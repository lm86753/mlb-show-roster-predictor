"""Database schema, migration and engine tests."""

import json
from datetime import datetime

import sqlalchemy as sa


def _old_schema_predictions(engine):
    """Create a predictions table as an older version of the app would have left it."""
    with engine.connect() as conn:
        conn.exec_driver_sql(
            "CREATE TABLE predictions ("
            "id INTEGER PRIMARY KEY, card_uuid VARCHAR(64), player_name VARCHAR(128), "
            "mlb_player_id INTEGER, current_ovr INTEGER, current_rarity VARCHAR(32), "
            "predicted_ovr_delta FLOAT)"
        )
        conn.commit()


def test_init_db_creates_every_table(tmp_path):
    from src.db import init_db

    Session = init_db(tmp_path / "fresh.db")
    with Session() as session:
        # Every ORM table is queryable on a fresh database.
        from src.db import AttributeChange, CardSnapshot, ModelMetrics, PlayerStatWindow, Prediction, RosterUpdate, TrainingExample

        assert session.query(Prediction).count() == 0
        assert session.query(AttributeChange).count() == 0
        assert session.query(CardSnapshot).count() == 0
        assert session.query(RosterUpdate).count() == 0
        assert session.query(TrainingExample).count() == 0
        assert session.query(PlayerStatWindow).count() == 0
        assert session.query(ModelMetrics).count() == 0


def test_migration_adds_every_missing_prediction_column(tmp_path):
    """An old predictions table must gain every column the ORM expects.

    Regression: the hardcoded migration list used to omit sample_size_ok,
    tier_jump_probability, attributes_json, avg_gap, direction_consensus,
    horizon_days and created_at, so queries against an upgraded DB failed
    with 'no such column'.
    """
    from src.db import Prediction, init_db

    db_path = tmp_path / "old.db"
    engine = sa.create_engine(f"sqlite:///{db_path}")
    _old_schema_predictions(engine)

    Session = init_db(db_path)
    expected = {c.name for c in Prediction.__table__.columns}
    with engine.connect() as conn:
        actual = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(predictions)")}
    assert expected <= actual, f"missing columns: {sorted(expected - actual)}"

    # And a full round-trip through the migrated table works.
    with Session() as session:
        session.add(Prediction(
            card_uuid="x", player_name="Y", current_ovr=85, current_rarity="Diamond",
            predicted_ovr_delta=0.0, upgrade_probability=0.5, downgrade_probability=0.1,
            investment_score=10.0, expected_value_per_card=5.0, roi_pct=1.0,
            tier_jump_probability=0.2, tier_down_probability=0.05, ovr_delta_sd=1.0,
            stats_json="{}", gold_probability=0.0, diamond_probability=0.0,
            ovr_move_probs_json="[]", sample_size_ok=1, horizon_days=1,
            attributes_json="[]", avg_gap=0.5, direction_consensus=0.4,
        ))
        session.commit()
        row = session.query(Prediction).first()
        assert row.sample_size_ok == 1
        assert row.avg_gap == 0.5
        assert row.direction_consensus == 0.4
        assert row.tier_jump_probability == 0.2


def test_migration_is_idempotent(tmp_path):
    from src.db import _migrate_predictions_columns, init_db

    db_path = tmp_path / "idem.db"
    engine = sa.create_engine(f"sqlite:///{db_path}")
    _old_schema_predictions(engine)
    init_db(db_path)
    _migrate_predictions_columns(engine)  # second pass must be a no-op
    _migrate_predictions_columns(engine)
    with engine.connect() as conn:
        cols = [row[1] for row in conn.exec_driver_sql("PRAGMA table_info(predictions)")]
    assert len(cols) == len(set(cols))


def test_migration_ignores_unrelated_tables(tmp_path):
    """A predictions table with extra/unknown columns must not break migration."""
    from src.db import _migrate_predictions_columns

    engine = sa.create_engine(f"sqlite:///{tmp_path / 'extra.db'}")
    with engine.connect() as conn:
        conn.exec_driver_sql(
            "CREATE TABLE predictions (id INTEGER PRIMARY KEY, card_uuid VARCHAR(64), legacy_col FLOAT)"
        )
        conn.commit()
    _migrate_predictions_columns(engine)
    with engine.connect() as conn:
        cols = {row[1] for row in conn.exec_driver_sql("PRAGMA table_info(predictions)")}
    assert "legacy_col" in cols


def test_safe_init_db_returns_none_when_unusable(tmp_path, monkeypatch):
    """A DB path that cannot be created must degrade to None, not raise."""
    import src.db as db

    # Clear any cached Session for a previous DB_PATH so this test doesn't
    # depend on collection order (init_db is lru_cached).
    db.init_db.cache_clear()
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory")
    monkeypatch.setattr(db, "DB_PATH", blocker / "sub" / "test.db")
    try:
        assert db.safe_init_db() is None
    finally:
        db.init_db.cache_clear()


def test_get_engine_creates_parent_dirs(tmp_path):
    from src.db import get_engine

    path = tmp_path / "a" / "b" / "c.db"
    get_engine(path)
    assert path.parent.is_dir()


def test_dumps_serializes_datetimes():
    from src.db import dumps

    out = json.loads(dumps({"t": datetime(2026, 6, 1), "n": 1}))
    assert out == {"t": "2026-06-01 00:00:00", "n": 1}