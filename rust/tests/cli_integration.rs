//! End-to-end tests: run the compiled `roster` binary against a seeded
//! fixture SQLite DB and check every command's JSON output.

use std::path::PathBuf;
use std::process::Command;

use chrono::{Duration, Utc};
use rusqlite::Connection;
use serde_json::Value;

const SCHEMA: &str = r#"
CREATE TABLE predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    card_uuid VARCHAR(64), player_name VARCHAR(128), mlb_player_id INTEGER,
    current_ovr INTEGER, current_rarity VARCHAR(32),
    predicted_ovr_delta FLOAT, upgrade_probability FLOAT, downgrade_probability FLOAT,
    investment_score FLOAT, expected_value_per_card FLOAT, roi_pct FLOAT,
    tier_jump_probability FLOAT, tier_down_probability FLOAT, ovr_delta_sd FLOAT,
    stats_json TEXT, gold_probability FLOAT, diamond_probability FLOAT,
    ovr_move_probs_json TEXT, sample_size_ok INTEGER, horizon_days INTEGER,
    attributes_json TEXT, avg_gap FLOAT, direction_consensus FLOAT, created_at DATETIME
);
CREATE TABLE card_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    card_uuid VARCHAR(64), player_name VARCHAR(128), team VARCHAR(64),
    position VARCHAR(16), ovr INTEGER, rarity VARCHAR(32), series VARCHAR(32),
    is_hitter INTEGER, mlb_player_id INTEGER
);
CREATE TABLE attribute_changes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    game_year INTEGER, update_id INTEGER, update_name VARCHAR(64), update_date VARCHAR(32),
    card_uuid VARCHAR(64), player_name VARCHAR(128), attribute_name VARCHAR(64),
    rating_before INTEGER, rating_after INTEGER, delta INTEGER,
    ovr_before INTEGER, ovr_after INTEGER, mlb_player_id INTEGER
);
"#;

const PRED_INSERTS: &str = r#"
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
"#;

const SNAPSHOT_INSERTS: &str = r#"
INSERT INTO card_snapshots (card_uuid, player_name, team, position, ovr, rarity, series, is_hitter, mlb_player_id)
VALUES ('u1','Shohei Ohtani','LAD','DH',99,'Diamond','Live',1,123),
       ('u3','Colt Young','BAL','RF',84,'Gold','Live',1,321);
"#;

struct Fixture {
    db: PathBuf,
    root: PathBuf,
    today: chrono::NaiveDate,
}

impl Fixture {
    fn new(tag: &str) -> Fixture {
        let dir = std::env::temp_dir().join(format!(
            "roster_it_{tag}_{}_{:?}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let db = dir.join("fixture.db");
        let conn = Connection::open(&db).unwrap();
        conn.execute_batch(SCHEMA).unwrap();
        conn.execute_batch(PRED_INSERTS).unwrap();
        conn.execute_batch(SNAPSHOT_INSERTS).unwrap();

        let today = Utc::now().date_naive();
        seed_history(&conn);
        seed_trend(&conn);
        seed_schedule(&conn, today);

        let root = dir.join("root");
        std::fs::create_dir_all(root.join("data").join("models")).unwrap();
        Fixture { db, root, today }
    }

    fn roster(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_roster"));
        cmd.arg("--db").arg(&self.db).arg("--root").arg(&self.root);
        cmd
    }

    fn run_json(&self, args: &[&str]) -> Value {
        let out = self.roster().args(args).output().unwrap();
        assert!(out.status.success(), "roster {args:?} failed: {}", String::from_utf8_lossy(&out.stderr));
        serde_json::from_slice(&out.stdout).unwrap_or_else(|e| panic!("roster {args:?} bad JSON: {e}"))
    }

    fn run_fail(&self, args: &[&str]) -> String {
        let out = self.roster().args(args).output().unwrap();
        assert!(!out.status.success(), "roster {args:?} unexpectedly succeeded");
        String::from_utf8_lossy(&out.stderr).to_string()
    }
}

fn seed_history(conn: &Connection) {
    let rows = [
        // (date, update_id, name, card, attr, before, after, delta, ovr_before, ovr_after)
        ("2026-05-01", 10, "May 1, 2026", "u1", "SPD", 70, 71, 1, 98, 98),
        ("2026-06-01", 11, "June 1, 2026", "u1", "CLTCH", 70, 68, -2, 99, 98),
        ("2026-07-01", 12, "July 1, 2026", "u1", "K/9 R", 80, 83, 3, 99, 99),
        ("2026-07-01", 12, "July 1, 2026", "u3", "VEL", 95, 94, -1, 90, 90),
    ];
    for (date, uid, name, card, attr, before, after, delta, ob, oa) in rows {
        conn.execute(
            "INSERT INTO attribute_changes (game_year, update_id, update_name, update_date, \
             card_uuid, player_name, attribute_name, rating_before, rating_after, delta, \
             ovr_before, ovr_after) VALUES (26, ?1, ?2, ?3, ?4, 'P', ?5, ?6, ?7, ?8, ?9, ?10)",
            rusqlite::params![uid, name, date, card, attr, before, after, delta, ob, oa],
        )
        .unwrap();
    }
}

fn seed_trend(conn: &Connection) {
    // 7 changes to one attribute (cap at 5) + 2 to another.
    for i in 1..=7 {
        conn.execute(
            "INSERT INTO attribute_changes (game_year, update_id, update_name, update_date, \
             card_uuid, player_name, attribute_name, rating_before, rating_after, delta, mlb_player_id) \
             VALUES (26, ?1, ?2, ?3, ?4, 'Trend Guy', 'contact_left', 70, ?5, 1, 55)",
            rusqlite::params![
                i,
                format!("U{i}"),
                format!("2026-{:02}-15", i),
                format!("t{i}"),
                70 + i
            ],
        )
        .unwrap();
    }
    for i in 1..=2 {
        conn.execute(
            "INSERT INTO attribute_changes (game_year, update_id, update_name, update_date, \
             card_uuid, player_name, attribute_name, rating_before, rating_after, delta, mlb_player_id) \
             VALUES (26, ?1, ?2, ?3, ?4, 'Trend Guy', 'SPD', 60, 61, 1, 55)",
            rusqlite::params![100 + i, format!("S{i}"), format!("2026-08-{:02}-01", i), format!("s{i}")],
        )
        .unwrap();
    }
}

fn seed_schedule(conn: &Connection, today: chrono::NaiveDate) {
    // Two majors 35 days apart (100+ distinct cards each) and one recent minor.
    let major1 = today - Duration::days(70);
    let major2 = today - Duration::days(35);
    let minor = today - Duration::days(10);
    for (date, uid, prefix, n) in [
        (major1.to_string(), 1, "m1", 100),
        (major2.to_string(), 2, "m2", 100),
        (minor.to_string(), 3, "mn", 1),
    ] {
        for i in 0..n {
            conn.execute(
                "INSERT INTO attribute_changes (game_year, update_id, update_name, update_date, \
                 card_uuid, player_name, attribute_name, rating_before, rating_after, delta) \
                 VALUES (26, ?1, ?2, ?3, ?4, 'X', 'contact_left', 70, 70, 0)",
                rusqlite::params![uid, format!("Update {date}"), date, format!("{prefix}_{i}")],
            )
            .unwrap();
        }
    }
}

// ── tests ───────────────────────────────────────────────────────────────────

#[test]
fn dashboard_shape_and_values() {
    let fx = Fixture::new("dash");
    let d = fx.run_json(&["dashboard"]);
    assert_eq!(d["count"], Value::from(3));
    let preds = d["predictions"].as_array().unwrap();
    let u1 = preds.iter().find(|p| p["card_uuid"] == "u1").unwrap();
    assert_eq!(u1["current_qs"], Value::from(10_000));
    assert_eq!(u1["team"], Value::String("LAD".into()));
    assert_eq!(u1["position"], Value::String("DH".into()));
    assert_eq!(u1["is_hitter"], Value::from(1));
    assert_eq!(u1["sample_size_ok"], Value::Bool(true));
    assert_eq!(u1["created_at"], Value::String("2026-10-08 02:37:31".into())); // .000000 stripped
    assert_eq!(u1["upgrade_probability"], Value::from(0.4));
    assert_eq!(u1["ovr_move_probs"], serde_json::json!([0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.1, 0.05, 0.05]));
    assert_eq!(u1["attributes"][0]["attribute_name"], Value::String("contact_left".into()));
    assert_eq!(u1["stats"]["season"]["avg"], Value::from(0.28));

    let u2 = preds.iter().find(|p| p["card_uuid"] == "u2").unwrap();
    assert_eq!(u2["upgrade_probability"], Value::from(0.0)); // NULL → 0.0
    assert_eq!(u2["current_qs"], Value::from(150)); // Silver 79
    assert_eq!(u2["team"], Value::Null); // no snapshot
    assert_eq!(u2["is_hitter"], Value::Null);
    assert_eq!(u2["sample_size_ok"], Value::Bool(false));
    assert_eq!(u2["created_at"], Value::String("2026-10-08 02:37:31.123456".into())); // micros kept
    assert_eq!(u2["mlb_player_id"], Value::Null);
    assert_eq!(u2["attributes"], Value::Array(vec![]));
    assert_eq!(u2["stats"], Value::Object(Default::default()));

    // update_status from the seeded schedule
    let status = &d["update_status"];
    assert_eq!(status["latest"], Value::String((fx.today - Duration::days(10)).to_string()));
    assert_eq!(status["days_since"], Value::from(10));
    assert_eq!(status["last_attribute_update"], Value::String((fx.today - Duration::days(35)).to_string()));
    assert_eq!(status["cadence_days"], Value::from(35));
    assert_eq!(status["next_expected"], Value::String(fx.today.to_string()));
    assert_eq!(status["days_until"], Value::from(0));
    assert_eq!(status["is_update_today"], Value::Bool(false));

    // no summary file in the fixture root → empty model
    assert_eq!(d["model"], Value::Object(Default::default()));
}

#[test]
fn dashboard_static_fallback_when_empty() {
    let fx = Fixture::new("static");
    // Empty predictions DB + a shipped static file → served verbatim.
    let empty = Connection::open(fx.db.with_file_name("empty.db")).unwrap();
    empty.execute_batch(SCHEMA).unwrap();
    drop(empty);
    let static_path = fx.root.join("data").join("static_predictions.json");
    std::fs::write(
        &static_path,
        r#"{"count": 7, "predictions": [{"card_uuid": "S"}], "static": true}"#,
    )
    .unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_roster"))
        .arg("--db")
        .arg(fx.db.with_file_name("empty.db"))
        .arg("--root")
        .arg(&fx.root)
        .args(["dashboard"])
        .output()
        .unwrap();
    assert!(out.status.success());
    let d: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(d["static"], Value::Bool(true));
    assert_eq!(d["count"], Value::from(7));
}

#[test]
fn predictions_sort_and_limit() {
    let fx = Fixture::new("preds");
    let d = fx.run_json(&["predictions"]);
    let uuids: Vec<&str> = d["predictions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["card_uuid"].as_str().unwrap())
        .collect();
    // default sort: expected_value_per_card DESC → u3 (400), u1 (250), u2 (NULL last)
    assert_eq!(uuids, vec!["u3", "u1", "u2"]);
    assert_eq!(d["count"], Value::from(3));
    // lightweight rows omit attributes/stats/snapshot keys
    assert!(d["predictions"][0].get("attributes").is_none());
    assert!(d["predictions"][0].get("team").is_none());
    assert!(d["predictions"][0].get("stats").is_none());

    let d = fx.run_json(&["predictions", "--limit", "2", "--sort", "upgrade_probability"]);
    assert_eq!(d["count"], Value::from(2));
    let uuids: Vec<&str> = d["predictions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["card_uuid"].as_str().unwrap())
        .collect();
    assert_eq!(uuids, vec!["u3", "u1"]); // 0.55, 0.4 (u2's 0.0 last)

    let err = fx.run_fail(&["predictions", "--sort", "nonsense"]);
    assert!(err.contains("invalid sort"), "{err}");
    let err = fx.run_fail(&["predictions", "--limit", "0"]);
    assert!(err.contains("limit"), "{err}");
}

#[test]
fn search_substring_and_wildcards() {
    let fx = Fixture::new("search");
    let d = fx.run_json(&["search", "oht"]);
    assert_eq!(d["count"], Value::from(1));
    assert_eq!(d["results"][0]["player_name"], Value::String("Shohei Ohtani".into()));
    assert_eq!(d["query"], Value::String("oht".into()));

    // Case-insensitive.
    assert_eq!(fx.run_json(&["search", "OHT"] )["count"], Value::from(1));

    // Wildcards are literal, not LIKE operators.
    assert_eq!(fx.run_json(&["search", "Col%"])["count"], Value::from(0));
    assert_eq!(fx.run_json(&["search", "C_l"])["count"], Value::from(0));
    // But a real substring still matches.
    assert_eq!(fx.run_json(&["search", "Col"])["count"], Value::from(1));

    assert!(!fx.run_fail(&["search", ""]).is_empty());
}

#[test]
fn player_detail_and_404() {
    let fx = Fixture::new("player");
    let p = fx.run_json(&["player", "u1"]);
    assert_eq!(p["player_name"], Value::String("Shohei Ohtani".into()));
    assert_eq!(p["roi_pct"], Value::from(2.5));
    assert_eq!(p["attributes"][0]["predicted_delta"], Value::from(1.0));

    let err = fx.run_fail(&["player", "missing"]);
    assert!(err.contains("not found"), "{err}");
}

#[test]
fn history_groups_and_normalizes() {
    let fx = Fixture::new("history");
    let d = fx.run_json(&["history", "u1"]);
    let updates = d["updates"].as_array().unwrap();
    assert_eq!(updates.len(), 3);
    assert_eq!(updates[0]["update_date"], Value::String("2026-07-01".into())); // most recent first
    assert_eq!(updates[0]["changes"][0]["attribute"], Value::String("k_per_9_r".into()));
    assert_eq!(updates[0]["ovr_before"], Value::from(99));
    assert_eq!(updates[1]["changes"][0]["attribute"], Value::String("batting_clutch".into()));
    assert_eq!(updates[2]["changes"][0]["attribute"], Value::String("speed".into()));
    assert_eq!(d["card_uuid"], Value::String("u1".into()));

    let d = fx.run_json(&["history", "u1", "--limit", "2"]);
    assert_eq!(d["updates"].as_array().unwrap().len(), 2);

    let d = fx.run_json(&["history", "nobody"]);
    assert_eq!(d["updates"], Value::Array(vec![]));
}

#[test]
fn trend_caps_five_per_attribute() {
    let fx = Fixture::new("trend");
    let d = fx.run_json(&["trend", "55"]);
    assert_eq!(d["player_name"], Value::String("Trend Guy".into()));
    let cl = d["trend"]["contact_left"].as_array().unwrap();
    assert_eq!(cl.len(), 5);
    assert_eq!(cl[0]["update_date"], Value::String("2026-07-15".into())); // newest first
    assert_eq!(cl[0]["attribute"], Value::String("contact_left".into()));
    let spd = d["trend"]["speed"].as_array().unwrap();
    assert_eq!(spd.len(), 2); // "SPD" normalized

    let err = fx.run_fail(&["trend", "999"]);
    assert!(err.contains("No historical data"), "{err}");
}

#[test]
fn changes_endpoint() {
    let fx = Fixture::new("changes");
    let d = fx.run_json(&["changes", "--limit", "1000"]);
    let all = d["changes"].as_array().unwrap();
    assert!(all.len() >= 4);
    // newest id first: the minor schedule insert ran last... check a known one exists
    assert!(all.iter().any(|c| c["player_name"] == "Trend Guy"));
    let d = fx.run_json(&["changes", "--limit", "3"]);
    assert_eq!(d["changes"].as_array().unwrap().len(), 3);
}

#[test]
fn export_static_writes_compact_file() {
    let fx = Fixture::new("export");
    let out = fx.root.join("data").join("static_predictions.json");
    let proc = fx.roster().args(["export-static"]).output().unwrap();
    assert!(proc.status.success(), "{}", String::from_utf8_lossy(&proc.stderr));
    let text = std::fs::read_to_string(&out).unwrap();
    assert!(!text.contains('\n'), "export must be compact single-line JSON");
    let d: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(d["count"], Value::from(3));
    assert_eq!(d["predictions"][0]["card_uuid"], Value::String("u1".into()));
}

#[test]
fn accuracy_projects_summary_file() {
    let fx = Fixture::new("acc");
    let summary = fx.root.join("data").join("models").join("backtest_summary.json");
    std::fs::write(
        &summary,
        r#"{"trained_on": ["2026-05-20"], "summary": {"attr_mae": 0.42}, "folds": [{"test_update": "2026-05-20"}]}"#,
    )
    .unwrap();
    let d = fx.run_json(&["accuracy"]);
    assert_eq!(d["trained_on"], serde_json::json!(["2026-05-20"]));
    assert_eq!(d["metrics"]["attr_mae"], Value::from(0.42));
    assert_eq!(d["folds"][0]["test_update"], Value::String("2026-05-20".into()));
    assert_eq!(d["stat_cutoff_days"], Value::Null);
    assert_eq!(d["ovr_weights"], Value::Object(Default::default()));

    // The dashboard embeds the same projection.
    let model = fx.run_json(&["dashboard"])["model"].clone();
    assert_eq!(model["metrics"]["attr_mae"], Value::from(0.42));
}

#[test]
fn missing_db_fails_clearly() {
    let fx = Fixture::new("nodB");
    let err = Command::new(env!("CARGO_BIN_EXE_roster"))
        .arg("--db")
        .arg(fx.db.with_file_name("does_not_exist.db"))
        .arg("--root")
        .arg(&fx.root)
        .args(["status"])
        .output()
        .unwrap();
    assert!(!err.status.success());
    let msg = String::from_utf8_lossy(&err.stderr);
    assert!(msg.contains("database not found"), "{msg}");
}

#[test]
fn status_command_matches_dashboard_block() {
    let fx = Fixture::new("status");
    let s = fx.run_json(&["status"]);
    let d = fx.run_json(&["dashboard"]);
    assert_eq!(s, d["update_status"]);
}

#[test]
fn serde_json_floats_round_trip_exactly() {
    // Without the float_roundtrip feature, serde_json's parser loses ~1 ULP
    // and exported model metrics drift from Python's json.dumps output.
    // Caught by the real-DB export equivalence proof (data/predictor.db).
    let v: Value = serde_json::from_str(r#"{"x": 0.9299999999999999}"#).unwrap();
    assert_eq!(
        serde_json::to_string(&v).unwrap(),
        r#"{"x":0.9299999999999999}"#
    );
}