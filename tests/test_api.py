"""API endpoint tests against a throwaway SQLite DB (no network, no real data)."""

import json

import pytest
from fastapi.testclient import TestClient

import src.api.main as main
import src.models.train as train_mod


@pytest.fixture(autouse=True)
def isolated_app(tmp_path, monkeypatch):
    """Fresh DB, no static predictions, no backtest summary for every test."""
    import src.db as db

    monkeypatch.setattr(db, "DB_PATH", tmp_path / "api_test.db")
    db.init_db.cache_clear()
    monkeypatch.setattr(main, "STATIC_PREDICTIONS_PATH", tmp_path / "missing_static.json")
    main._static_predictions.cache_clear()
    monkeypatch.setattr(train_mod, "SUMMARY_PATH", tmp_path / "missing_summary.json")
    yield
    db.init_db.cache_clear()
    main._static_predictions.cache_clear()


@pytest.fixture
def client():
    return TestClient(main.app)


def make_prediction(**overrides):
    from src.db import Prediction

    base = dict(
        card_uuid="uuid-1",
        player_name="Shohei Ohtani",
        mlb_player_id=123,
        current_ovr=85,
        current_rarity="Diamond",
        predicted_ovr_delta=0.5,
        ovr_delta_sd=1.0,
        upgrade_probability=0.4,
        downgrade_probability=0.1,
        tier_jump_probability=0.2,
        tier_down_probability=0.05,
        gold_probability=0.0,
        diamond_probability=1.0,
        ovr_move_probs_json="[0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.1, 0.05, 0.05]",
        sample_size_ok=1,
        avg_gap=1.2,
        direction_consensus=0.3,
        investment_score=30.0,
        expected_value_per_card=250.0,
        roi_pct=2.5,
        attributes_json='[{"attribute_name": "contact_left", "predicted_delta": 1.0}]',
        stats_json='{"group": "hitting", "season": {"avg": 0.28}}',
    )
    base.update(overrides)
    return Prediction(**base)


def seed(rows, snapshots=(), changes=()):
    import src.db as db

    Session = db.init_db()
    with Session() as session:
        for r in rows:
            session.add(r)
        for s in snapshots:
            session.add(s)
        for c in changes:
            session.add(c)
        session.commit()
    return Session


# ── basic endpoints ──────────────────────────────────────────────────────────

def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_card_image_redirects_to_cdn(client):
    r = client.get("/card-image/abc123", follow_redirects=False)
    assert r.status_code == 307
    assert r.headers["location"] == "https://cards.theshow.com/mlb26/abc123-baked-sm.webp"
    r = client.get("/card-image/abc123", params={"size": "lg"}, follow_redirects=False)
    assert r.headers["location"].endswith("abc123-baked-lg.webp")


def test_card_image_rejects_unknown_size(client):
    assert client.get("/card-image/abc123", params={"size": "xl"}).status_code == 422


def test_dashboard_empty_db(client):
    d = client.get("/dashboard").json()
    assert d["count"] == 0
    assert d["predictions"] == []
    assert d["model"] == {}
    assert d["update_status"]["latest"] is None


def test_dashboard_falls_back_to_static_file(client, tmp_path, monkeypatch):
    path = tmp_path / "static.json"
    path.write_text(json.dumps({"count": 1, "predictions": [{"card_uuid": "S"}], "static": True}))
    monkeypatch.setattr(main, "STATIC_PREDICTIONS_PATH", path)
    main._static_predictions.cache_clear()
    d = client.get("/dashboard").json()
    assert d["static"] is True
    assert d["predictions"][0]["card_uuid"] == "S"


def test_dashboard_serializes_predictions(client):
    from src.db import CardSnapshot

    seed(
        [make_prediction()],
        snapshots=[CardSnapshot(game_year=26, card_uuid="uuid-1", player_name="Shohei Ohtani",
                                team="LAD", position="DH", ovr=85, rarity="Diamond",
                                series="Live", is_hitter=1, mlb_player_id=123)],
    )
    d = client.get("/dashboard").json()
    assert d["count"] == 1
    p = d["predictions"][0]
    assert p["card_uuid"] == "uuid-1"
    assert p["current_qs"] == 3000          # quicksell for OVR 85
    assert p["team"] == "LAD"
    assert p["position"] == "DH"
    assert p["ovr_move_probs"] == [0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.1, 0.05, 0.05]
    assert p["attributes"][0]["attribute_name"] == "contact_left"
    assert p["stats"]["group"] == "hitting"
    assert p["sample_size_ok"] is True


def test_predictions_sort_and_limit(client):
    seed([
        make_prediction(card_uuid="a", player_name="A", expected_value_per_card=100.0),
        make_prediction(card_uuid="b", player_name="B", expected_value_per_card=300.0),
        make_prediction(card_uuid="c", player_name="C", expected_value_per_card=200.0),
    ])
    d = client.get("/predictions").json()
    assert [p["card_uuid"] for p in d["predictions"]] == ["b", "c", "a"]
    assert "attributes" not in d["predictions"][0]  # lightweight rows

    d = client.get("/predictions", params={"limit": 2, "sort": "upgrade_probability"}).json()
    assert d["count"] == 2


def test_predictions_rejects_bad_params(client):
    assert client.get("/predictions", params={"sort": "drop table"}).status_code == 422
    assert client.get("/predictions", params={"limit": 0}).status_code == 422
    assert client.get("/predictions", params={"limit": 501}).status_code == 422


def test_player_404(client):
    assert client.get("/player/nope").status_code == 404


def test_player_detail(client):
    from src.db import CardSnapshot

    seed(
        [make_prediction()],
        snapshots=[CardSnapshot(game_year=26, card_uuid="uuid-1", player_name="Shohei Ohtani",
                                team="LAD", position="DH", ovr=85, rarity="Diamond",
                                series="Live", is_hitter=1, mlb_player_id=123)],
    )
    p = client.get("/player/uuid-1").json()
    assert p["player_name"] == "Shohei Ohtani"
    assert p["attributes"][0]["predicted_delta"] == 1.0
    assert p["stats"]["season"]["avg"] == 0.28


def test_player_search_substring(client):
    seed([
        make_prediction(card_uuid="a", player_name="Aaron Judge"),
        make_prediction(card_uuid="b", player_name="Gerrit Cole"),
    ])
    d = client.get("/player-search", params={"q": "Cole"}).json()
    assert d["count"] == 1
    assert d["results"][0]["player_name"] == "Gerrit Cole"
    assert client.get("/player-search", params={"q": ""}).status_code == 422


def test_player_search_escapes_like_wildcards(client):
    seed([
        make_prediction(card_uuid="a", player_name="Colt"),
        make_prediction(card_uuid="b", player_name="Cole"),
    ])
    # "%" must be matched literally, not as a SQL LIKE wildcard.
    d = client.get("/player-search", params={"q": "Col%"}).json()
    assert d["count"] == 0
    d = client.get("/player-search", params={"q": "C_l"}).json()
    assert d["count"] == 0  # no name contains a literal underscore
    d = client.get("/player-search", params={"q": "ole"}).json()
    assert d["count"] == 1
    assert d["results"][0]["player_name"] == "Cole"


def test_player_history_groups_by_update(client):
    from src.db import AttributeChange

    changes = [
        AttributeChange(game_year=26, update_id=1, update_name="June 1, 2026", update_date="2026-06-01",
                        card_uuid="u1", player_name="P", attribute_name="K/9 R", delta=3,
                        rating_before=80, rating_after=83, ovr_before=85, ovr_after=85),
        AttributeChange(game_year=26, update_id=2, update_name="July 1, 2026", update_date="2026-07-01",
                        card_uuid="u1", player_name="P", attribute_name="CLTCH", delta=-2,
                        rating_before=70, rating_after=68, ovr_before=85, ovr_after=84),
        AttributeChange(game_year=26, update_id=3, update_name="Aug 1, 2026", update_date="2026-08-01",
                        card_uuid="u1", player_name="P", attribute_name="SPD", delta=1,
                        rating_before=60, rating_after=61, ovr_before=84, ovr_after=84),
    ]
    seed([], changes=changes)
    d = client.get("/player-history/u1").json()
    assert [u["update_date"] for u in d["updates"]] == ["2026-08-01", "2026-07-01", "2026-06-01"]
    assert d["updates"][0]["changes"][0]["attribute"] == "speed"  # normalized from SPD
    assert d["updates"][0]["ovr_before"] == 84

    assert client.get("/player-history/unknown").json()["updates"] == []


def test_player_trend_404_when_no_data(client):
    assert client.get("/player-trend/999").status_code == 404


def test_player_trend_caps_five_per_attribute(client):
    from src.db import AttributeChange

    changes = [
        AttributeChange(game_year=26, update_id=i, update_name=f"U{i}", update_date=f"2026-{m:02d}-15",
                        card_uuid=f"u{i}", player_name="P", mlb_player_id=55,
                        attribute_name="contact_left", delta=1, rating_before=70 + i, rating_after=71 + i)
        for i, m in enumerate(range(1, 8), start=1)
    ]
    seed([], changes=changes)
    d = client.get("/player-trend/55").json()
    assert d["player_name"] == "P"
    trend = d["trend"]["contact_left"]
    assert len(trend) == 5
    assert trend[0]["update_date"] == "2026-07-15"  # most recent first


def test_history_changes(client):
    from src.db import AttributeChange

    seed([], changes=[
        AttributeChange(game_year=26, update_id=1, update_name="June 1, 2026", update_date="2026-06-01",
                        card_uuid="u1", player_name="P1", attribute_name="SPD", delta=2,
                        rating_before=60, rating_after=62),
        AttributeChange(game_year=25, update_id=2, update_name="May 1, 2025", update_date="2025-05-01",
                        card_uuid="u2", player_name="P2", attribute_name="VEL", delta=-1,
                        rating_before=90, rating_after=89),
    ])
    d = client.get("/history/changes").json()
    assert len(d["changes"]) == 2
    by_name = {c["player_name"]: c for c in d["changes"]}
    assert by_name["P1"]["attribute"] == "speed"
    assert by_name["P2"]["attribute"] == "pitch_velocity"
    assert by_name["P2"]["game_year"] == 25
    assert len(client.get("/history/changes", params={"limit": 1}).json()["changes"]) == 1


def test_accuracy_returns_summary_file(client, tmp_path, monkeypatch):
    payload = {"trained_on": ["2026-05-20"], "summary": {"attr_mae": 0.42}, "folds": [{"test_update": "2026-05-20"}]}
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(payload))
    monkeypatch.setattr(train_mod, "SUMMARY_PATH", path)
    # /accuracy serves the model summary projected onto dashboard keys.
    d = client.get("/accuracy").json()
    assert d["trained_on"] == ["2026-05-20"]
    assert d["metrics"] == {"attr_mae": 0.42}
    assert d["folds"] == [{"test_update": "2026-05-20"}]
    # /dashboard embeds the same projection under "model".
    model = client.get("/dashboard").json()["model"]
    assert model["trained_on"] == ["2026-05-20"]
    assert model["metrics"] == {"attr_mae": 0.42}


def test_db_unavailable_degrades_gracefully(client, monkeypatch):
    monkeypatch.setattr(main, "safe_init_db", lambda: None)
    assert client.get("/player/x").status_code == 503
    assert client.get("/player-history/x").status_code == 503
    assert client.get("/player-trend/1").status_code == 503
    d = client.get("/dashboard").json()
    assert d["count"] == 0
    assert client.get("/predictions").json() == {"count": 0, "predictions": []}
    assert client.get("/player-search", params={"q": "x"}).json()["count"] == 0
    assert client.get("/history/changes").json() == {"changes": []}