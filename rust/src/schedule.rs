//! Port of `src.models.predict.update_schedule` + `src.api.main._update_status`:
//! last / next monthly attribute update from the observed cadence.

use anyhow::Result;
use chrono::{Datelike, Duration, NaiveDate, Utc};
use rusqlite::Connection;
use serde_json::{json, Value};

/// An update touching at least this many distinct cards is a major
/// (monthly attribute) update — `src.config.MAJOR_UPDATE_MIN_CARDS`.
pub const MAJOR_UPDATE_MIN_CARDS: i64 = 100;

/// Fallback cadence when fewer than two majors are observed.
const DEFAULT_CADENCE_DAYS: i64 = 35;

pub fn update_status(conn: &Connection, today: Option<NaiveDate>) -> Value {
    let today = today.unwrap_or_else(|| Utc::now().date_naive());
    match build_status(conn, today) {
        Ok(status) => status,
        // Mirror the Python `_update_status` error shape.
        Err(err) => json!({
            "latest": null,
            "days_since": null,
            "days_until": null,
            "next_expected": null,
            "is_update_today": false,
            "error": err.to_string(),
        }),
    }
}

fn build_status(conn: &Connection, today: NaiveDate) -> Result<Value> {
    let mut stmt = conn.prepare(
        "SELECT update_date, COUNT(DISTINCT card_uuid) AS n
           FROM attribute_changes
          WHERE update_date IS NOT NULL
          GROUP BY update_date",
    )?;
    let rows = stmt.query_map([], |row| {
        let date: Option<String> = row.get(0)?;
        let n: i64 = row.get(1)?;
        Ok((date, n))
    })?;

    // (date, distinct_cards); unparseable dates are skipped (the Python side
    // would surface them as an error — being lenient here is intentional).
    let mut dated: Vec<(NaiveDate, i64)> = Vec::new();
    for row in rows {
        let (date_str, n) = row?;
        if let Some(d) = date_str.and_then(|s| parse_day(&s)) {
            dated.push((d, n));
        }
    }
    dated.sort_by_key(|(d, _)| *d);

    let all_dates: Vec<NaiveDate> = dated.iter().map(|(d, _)| *d).collect();
    let majors: Vec<NaiveDate> = dated
        .iter()
        .filter(|(_, n)| *n >= MAJOR_UPDATE_MIN_CARDS)
        .map(|(d, _)| *d)
        .collect();

    let latest = all_dates.last().copied();
    let last_major = majors.last().copied();

    let mut status = json!({
        "latest": latest.map(|d| d.to_string()),
        "days_since": latest.map(|d| (today - d).num_days()),
        "is_update_today": latest == Some(today),
        "last_attribute_update": last_major.map(|d| d.to_string()),
        "next_expected": null,
        "days_until": null,
    });

    if !majors.is_empty() {
        // Gaps between consecutive majors within the same calendar year,
        // exactly like the Python `zip(majors, majors[1:])` filter.
        let mut gaps: Vec<i64> = majors
            .windows(2)
            .filter(|w| w[0].year() == w[1].year())
            .map(|w| (w[1] - w[0]).num_days())
            .collect();
        gaps.sort_unstable();
        let cadence = median_i64(&gaps).map(|m| m.max(1)).unwrap_or(DEFAULT_CADENCE_DAYS);

        let mut nxt = majors[majors.len() - 1] + Duration::days(cadence);
        let mut guard = 0;
        while nxt < today && guard < 10_000 {
            nxt += Duration::days(cadence);
            guard += 1;
        }
        status["next_expected"] = json!(nxt.to_string());
        status["days_until"] = json!((nxt - today).num_days());
        status["cadence_days"] = json!(cadence);
    }
    Ok(status)
}

/// Integer median like `int(np.median(...))`: mean of the two middle values
/// for even counts, truncated toward zero (gaps are positive here, so integer
/// division matches float division + truncation).
fn median_i64(sorted: &[i64]) -> Option<i64> {
    if sorted.is_empty() {
        return None;
    }
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        Some(sorted[mid])
    } else {
        Some((sorted[mid - 1] + sorted[mid]) / 2)
    }
}

/// "2026-06-18" or "2026-06-18 00:00:00" → date (Python takes `d[:10]`).
fn parse_day(s: &str) -> Option<NaiveDate> {
    NaiveDate::parse_from_str(&s[..s.len().min(10)], "%Y-%m-%d").ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_matches_numpy_int_median() {
        assert_eq!(median_i64(&[]), None);
        assert_eq!(median_i64(&[5]), Some(5));
        assert_eq!(median_i64(&[1, 2]), Some(1)); // int(1.5) → 1
        assert_eq!(median_i64(&[1, 2, 3]), Some(2));
        assert_eq!(median_i64(&[10, 20, 30, 40]), Some(25));
        assert_eq!(median_i64(&[3, 7]), Some(5));
    }

    #[test]
    fn parse_day_variants() {
        assert_eq!(parse_day("2026-06-18"), Some(NaiveDate::from_ymd_opt(2026, 6, 18).unwrap()));
        assert_eq!(parse_day("2026-06-18 12:00:00"), Some(NaiveDate::from_ymd_opt(2026, 6, 18).unwrap()));
        assert_eq!(parse_day("not-a-date"), None);
        assert_eq!(parse_day(""), None);
    }
}