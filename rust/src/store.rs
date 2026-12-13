//! SQLite read path: the same queries and JSON shapes as the FastAPI
//! backend (`src/api/main.py`), without the Python/FastAPI/SQLAlchemy stack.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use rusqlite::{Connection, OpenFlags};
use serde_json::{Map, Value};

use crate::normalize::normalize_attr_name;
use crate::quicksell::quicksell_value;
use crate::schedule;

/// Columns shared by every prediction query, in `serialize_prediction` index order.
const PRED_COLS: &str = "card_uuid, player_name, mlb_player_id, current_ovr, current_rarity, \
     predicted_ovr_delta, ovr_delta_sd, upgrade_probability, downgrade_probability, \
     tier_jump_probability, tier_down_probability, gold_probability, diamond_probability, \
     ovr_move_probs_json, sample_size_ok, avg_gap, direction_consensus, investment_score, \
     expected_value_per_card, roi_pct, created_at, attributes_json, stats_json";

pub const SORT_FIELDS: &[&str] = &[
    "expected_value_per_card",
    "predicted_ovr_delta",
    "upgrade_probability",
    "downgrade_probability",
];

pub fn open_readonly(db: &Path) -> Result<Connection> {
    if !db.exists() {
        bail!(
            "database not found: {}\nRun the Python pipeline first (scripts/daily_predict.py).",
            db.display()
        );
    }
    Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY)
        .with_context(|| format!("cannot open {}", db.display()))
}

// ── row helpers ─────────────────────────────────────────────────────────────

fn opt_str(row: &rusqlite::Row, i: usize) -> rusqlite::Result<Value> {
    Ok(row.get::<_, Option<String>>(i)?.map(Value::String).unwrap_or(Value::Null))
}

fn opt_i64(row: &rusqlite::Row, i: usize) -> rusqlite::Result<Value> {
    Ok(row.get::<_, Option<i64>>(i)?.map(Value::from).unwrap_or(Value::Null))
}

fn opt_f64(row: &rusqlite::Row, i: usize) -> rusqlite::Result<Value> {
    Ok(row.get::<_, Option<f64>>(i)?.map(Value::from).unwrap_or(Value::Null))
}

/// Python `p.X or 0.0`: NULL becomes 0.0.
fn prob_or_zero(row: &rusqlite::Row, i: usize) -> rusqlite::Result<Value> {
    Ok(Value::from(row.get::<_, Option<f64>>(i)?.unwrap_or(0.0)))
}

/// Python `str(datetime)`: SQLAlchemy stores "YYYY-MM-DD HH:MM:SS.ffffff";
/// str() drops a zero microsecond part.
fn format_created_at(row: &rusqlite::Row, i: usize) -> rusqlite::Result<Value> {
    match row.get::<_, Option<String>>(i)? {
        None => Ok(Value::Null),
        Some(s) => Ok(Value::String(
            s.strip_suffix(".000000").map(str::to_string).unwrap_or(s),
        )),
    }
}

fn parse_json_or(row: &rusqlite::Row, i: usize, default: Value) -> rusqlite::Result<Value> {
    Ok(match row.get::<_, Option<String>>(i)? {
        Some(t) => serde_json::from_str::<Value>(&t).unwrap_or(default),
        None => default,
    })
}

#[derive(Clone)]
pub struct Snapshot {
    pub team: Option<String>,
    pub position: Option<String>,
    pub is_hitter: Option<i64>,
}

fn snapshot_value(snap: Option<&Snapshot>) -> [Value; 3] {
    [
        snap.and_then(|s| s.team.clone()).map(Value::String).unwrap_or(Value::Null),
        snap.and_then(|s| s.position.clone()).map(Value::String).unwrap_or(Value::Null),
        snap.and_then(|s| s.is_hitter).map(Value::from).unwrap_or(Value::Null),
    ]
}

/// One serialized prediction, mirroring `_serialize`.
/// `with_attrs=false` omits attributes/stats and the snapshot trio entirely,
/// exactly like `_serialize(p, with_attrs=False)`.
fn serialize_prediction(row: &rusqlite::Row, snap: Option<&Snapshot>, with_attrs: bool) -> rusqlite::Result<Value> {
    let current_ovr: Option<i64> = row.get(3)?;
    let sample_size_ok: Option<i64> = row.get(14)?;

    let mut out = Map::new();
    out.insert("card_uuid".into(), opt_str(row, 0)?);
    out.insert("player_name".into(), opt_str(row, 1)?);
    out.insert("mlb_player_id".into(), opt_i64(row, 2)?);
    out.insert("current_ovr".into(), current_ovr.map(Value::from).unwrap_or(Value::Null));
    out.insert("current_rarity".into(), opt_str(row, 4)?);
    out.insert("current_qs".into(), Value::from(quicksell_value(current_ovr)));
    out.insert("predicted_ovr_delta".into(), opt_f64(row, 5)?);
    out.insert("ovr_delta_sd".into(), opt_f64(row, 6)?);
    out.insert("upgrade_probability".into(), prob_or_zero(row, 7)?);
    out.insert("downgrade_probability".into(), prob_or_zero(row, 8)?);
    out.insert("tier_jump_probability".into(), prob_or_zero(row, 9)?);
    out.insert("tier_down_probability".into(), prob_or_zero(row, 10)?);
    out.insert("gold_probability".into(), prob_or_zero(row, 11)?);
    out.insert("diamond_probability".into(), prob_or_zero(row, 12)?);
    out.insert("ovr_move_probs".into(), parse_json_or(row, 13, Value::Array(vec![]))?);
    out.insert("sample_size_ok".into(), Value::Bool(sample_size_ok.unwrap_or(0) != 0));
    out.insert("avg_gap".into(), opt_f64(row, 15)?);
    out.insert("direction_consensus".into(), opt_f64(row, 16)?);
    out.insert("investment_score".into(), opt_f64(row, 17)?);
    out.insert("expected_value_per_card".into(), opt_f64(row, 18)?);
    out.insert("roi_pct".into(), opt_f64(row, 19)?);
    out.insert("created_at".into(), format_created_at(row, 20)?);

    if snap.is_some() || with_attrs {
        let [team, position, is_hitter] = snapshot_value(snap);
        out.insert("team".into(), team);
        out.insert("position".into(), position);
        out.insert("is_hitter".into(), is_hitter);
    }
    if with_attrs {
        out.insert("attributes".into(), parse_json_or(row, 21, Value::Array(vec![]))?);
        out.insert("stats".into(), parse_json_or(row, 22, Value::Object(Map::new()))?);
    }
    Ok(Value::Object(out))
}

fn query_prediction_values(
    conn: &Connection,
    sql: &str,
    params: &[&dyn rusqlite::types::ToSql],
    snaps: Option<&HashMap<String, Snapshot>>,
    with_attrs: bool,
) -> Result<Vec<Value>> {
    let full = if sql.is_empty() {
        format!("SELECT {PRED_COLS} FROM predictions")
    } else {
        format!("SELECT {PRED_COLS} FROM predictions {sql}")
    };
    let mut stmt = conn.prepare(&full)?;
    let owned: Vec<Value> = stmt
        .query_map(params, |row| {
            let uuid: Option<String> = row.get(0)?;
            let snap = snaps.and_then(|m| m.get(uuid.as_deref().unwrap_or("")));
            serialize_prediction(row, snap, with_attrs)
        })
        .context("prediction query failed")?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    Ok(owned)
}

pub fn all_snapshots(conn: &Connection) -> Result<HashMap<String, Snapshot>> {
    let mut stmt = conn.prepare("SELECT card_uuid, team, position, is_hitter FROM card_snapshots")?;
    let rows = stmt.query_map([], |row| {
        Ok((
            row.get::<_, String>(0)?,
            Snapshot {
                team: row.get(1)?,
                position: row.get(2)?,
                is_hitter: row.get(3)?,
            },
        ))
    })?;
    let mut map = HashMap::new();
    for row in rows {
        let (uuid, snap) = row?;
        map.insert(uuid, snap); // last one wins, like the Python dict comprehension
    }
    Ok(map)
}

// ── endpoints ───────────────────────────────────────────────────────────────

/// GET /dashboard (including the static-file fallback for an empty DB).
pub fn dashboard(conn: &Connection, root: &Path) -> Result<Value> {
    let empty = |conn: &Connection| -> Result<Value> {
        if let Some(static_value) = read_static_predictions(root) {
            return Ok(static_value);
        }
        Ok(json_obj([
            ("count", Value::from(0)),
            ("predictions", Value::Array(vec![])),
            ("update_status", schedule::update_status(conn, None)),
            ("model", model_summary(root)),
        ]))
    };

    let snaps = all_snapshots(conn)?;
    let preds = query_prediction_values(conn, "", &[], Some(&snaps), true)?;
    if preds.is_empty() {
        return empty(conn);
    }
    Ok(json_obj([
        ("count", Value::from(preds.len() as i64)),
        ("predictions", Value::Array(preds)),
        ("update_status", schedule::update_status(conn, None)),
        ("model", model_summary(root)),
    ]))
}

/// GET /predictions?limit=&sort=
pub fn top_predictions(conn: &Connection, limit: i64, sort: &str) -> Result<Value> {
    if !SORT_FIELDS.contains(&sort) {
        bail!("invalid sort '{sort}' (expected one of: {})", SORT_FIELDS.join(", "));
    }
    let sql = format!("ORDER BY {sort} DESC LIMIT ?1");
    let preds = query_prediction_values(conn, &sql, &[&limit], None, false)?;
    Ok(json_obj([
        ("count", Value::from(preds.len() as i64)),
        ("predictions", Value::Array(preds)),
    ]))
}

/// GET /player-search?q=
pub fn search_players(conn: &Connection, query: &str) -> Result<Value> {
    // Escape LIKE wildcards exactly like the hardened Python endpoint.
    let escaped = query.replace('\\', "\\\\").replace('%', "\\%").replace('_', "\\_");
    let pattern = format!("%{escaped}%");
    let sql = "WHERE player_name LIKE ?1 ESCAPE '\\' ORDER BY expected_value_per_card DESC LIMIT 50";
    let results = query_prediction_values(conn, sql, &[&pattern], None, false)?;
    Ok(json_obj([
        ("query", Value::String(query.to_string())),
        ("count", Value::from(results.len() as i64)),
        ("results", Value::Array(results)),
    ]))
}

/// GET /player/{uuid} — 404 becomes an error exit.
pub fn player_detail(conn: &Connection, uuid: &str) -> Result<Value> {
    let snaps = all_snapshots(conn)?;
    let sql = "WHERE card_uuid = ?1 LIMIT 1";
    let mut preds = query_prediction_values(conn, sql, &[&uuid], Some(&snaps), true)?;
    match preds.len() {
        0 => bail!("Player prediction not found"),
        _ => Ok(preds.pop().unwrap_or(Value::Null)),
    }
}

/// GET /player-history/{uuid}?limit=
pub fn player_history(conn: &Connection, uuid: &str, limit: i64) -> Result<Value> {
    let sql = "SELECT update_date, update_name, ovr_before, ovr_after, attribute_name, \
               rating_before, rating_after, delta \
         FROM attribute_changes WHERE card_uuid = ?1 \
        ORDER BY update_date DESC, id ASC";
    let mut stmt = conn.prepare(sql)?;
    // serde_json maps keep insertion order (preserve_order feature), matching
    // the Python dict's first-seen grouping.
    let mut groups: Map<String, Value> = Map::new();
    {
        let mut rows = stmt.query([uuid])?;
        while let Some(row) = rows.next()? {
            let key = row.get::<_, Option<String>>(0)?.unwrap_or_default();
            let entry = groups.entry(key).or_insert_with(|| {
                json_obj([
                    ("update_date", opt_str_raw(&row, 0)),
                    ("update_name", opt_str_raw(&row, 1)),
                    ("ovr_before", opt_i64_raw(&row, 2)),
                    ("ovr_after", opt_i64_raw(&row, 3)),
                    ("changes", Value::Array(vec![])),
                ])
            });
            let attr = normalize_attr_name(&row.get::<_, Option<String>>(4)?.unwrap_or_default());
            entry
                .as_object_mut()
                .context("history group malformed")?
                .get_mut("changes")
                .and_then(Value::as_array_mut)
                .context("history changes malformed")?
                .push(json_obj([
                    ("attribute", Value::String(attr)),
                    ("rating_before", opt_i64_raw(&row, 5)),
                    ("rating_after", opt_i64_raw(&row, 6)),
                    ("delta", opt_i64_raw(&row, 7)),
                ]));
        }
    }
    let updates: Vec<Value> = groups.into_values().take(limit as usize).collect();
    Ok(json_obj([
        ("card_uuid", Value::String(uuid.to_string())),
        ("updates", Value::Array(updates)),
    ]))
}

/// GET /player-trend/{mlb_id} — 404 becomes an error exit.
pub fn player_trend(conn: &Connection, mlb_id: i64) -> Result<Value> {
    let sql = "SELECT attribute_name, rating_before, rating_after, delta, update_date, \
               update_name, player_name \
         FROM attribute_changes WHERE mlb_player_id = ?1 \
        ORDER BY update_date DESC, id DESC";
    let mut stmt = conn.prepare(sql)?;
    let mut rows = stmt.query([mlb_id])?;

    let mut player_name: Option<String> = None;
    let mut trend: Map<String, Value> = Map::new();
    let mut counts: HashMap<String, usize> = HashMap::new();
    while let Some(row) = rows.next()? {
        if player_name.is_none() {
            player_name = row.get::<_, Option<String>>(6)?;
        }
        let attr = normalize_attr_name(&row.get::<_, Option<String>>(0)?.unwrap_or_default());
        let count = counts.entry(attr.clone()).or_insert(0);
        if *count >= 5 {
            continue; // most recent five per attribute, like the Python endpoint
        }
        *count += 1;
        trend
            .entry(attr.clone())
            .or_insert_with(|| Value::Array(vec![]))
            .as_array_mut()
            .context("trend malformed")?
            .push(json_obj([
                ("attribute", Value::String(attr)),
                ("rating_before", opt_i64_raw(&row, 1)),
                ("rating_after", opt_i64_raw(&row, 2)),
                ("delta", opt_i64_raw(&row, 3)),
                ("update_date", opt_str_raw(&row, 4)),
                ("update_name", opt_str_raw(&row, 5)),
            ]));
    }
    if trend.is_empty() {
        bail!("No historical data for MLB player ID {mlb_id}");
    }
    Ok(json_obj([
        ("mlb_player_id", Value::from(mlb_id)),
        ("player_name", player_name.map(Value::String).unwrap_or(Value::Null)),
        ("trend", Value::Object(trend)),
    ]))
}

/// GET /history/changes?limit=
pub fn historical_changes(conn: &Connection, limit: i64) -> Result<Value> {
    let sql = "SELECT player_name, attribute_name, delta, update_name, game_year \
         FROM attribute_changes ORDER BY id DESC LIMIT ?1";
    let mut stmt = conn.prepare(sql)?;
    let mut rows = stmt.query([limit])?;
    let mut out = Vec::new();
    while let Some(row) = rows.next()? {
        out.push(json_obj([
            ("player_name", opt_str_raw(&row, 0)),
            (
                "attribute",
                Value::String(normalize_attr_name(&row.get::<_, Option<String>>(1)?.unwrap_or_default())),
            ),
            ("delta", opt_i64_raw(&row, 2)),
            ("update", opt_str_raw(&row, 3)),
            ("game_year", opt_i64_raw(&row, 4)),
        ]));
    }
    Ok(json_obj([("changes", Value::Array(out))]))
}

// ── small constructors ──────────────────────────────────────────────────────

fn json_obj<const N: usize>(pairs: [(&str, Value); N]) -> Value {
    Value::Object(Map::from_iter(pairs.into_iter().map(|(k, v)| (k.to_string(), v))))
}

fn opt_str_raw(row: &rusqlite::Row, i: usize) -> Value {
    row.get::<_, Option<String>>(i).ok().flatten().map(Value::String).unwrap_or(Value::Null)
}

fn opt_i64_raw(row: &rusqlite::Row, i: usize) -> Value {
    row.get::<_, Option<i64>>(i).ok().flatten().map(Value::from).unwrap_or(Value::Null)
}

// ── files: static predictions + model summary ───────────────────────────────

pub fn read_static_predictions(root: &Path) -> Option<Value> {
    let path = root.join("data").join("static_predictions.json");
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

/// `_model_summary`: project backtest_summary.json onto the dashboard keys.
pub fn model_summary(root: &Path) -> Value {
    let path = root.join("data").join("models").join("backtest_summary.json");
    let Ok(text) = std::fs::read_to_string(path) else {
        return Value::Object(Map::new());
    };
    let Ok(s) = serde_json::from_str::<Value>(&text) else {
        return Value::Object(Map::new());
    };
    // `.get(key).cloned().unwrap_or(default)` mirrors Python `s.get(key, default)`:
    // a present-but-null key stays null.
    let get = |key: &str, default: Value| s.get(key).cloned().unwrap_or(default);
    json_obj([
        ("trained_on", get("trained_on", Value::Array(vec![]))),
        ("metrics", get("summary", Value::Object(Map::new()))),
        ("folds", get("folds", Value::Array(vec![]))),
        ("ovr_weights", get("ovr_weights", Value::Object(Map::new()))),
        ("stat_cutoff_days", s.get("stat_cutoff_days").cloned().unwrap_or(Value::Null)),
        ("last_update_review", get("last_update_review", Value::Object(Map::new()))),
        ("by_attribute", get("by_attribute", Value::Object(Map::new()))),
        ("calibration", get("calibration", Value::Object(Map::new()))),
    ])
}

/// GET /accuracy — the same projection as the dashboard's "model" key.
pub fn accuracy(root: &Path) -> Value {
    model_summary(root)
}