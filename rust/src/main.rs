mod normalize;
mod quicksell;
mod schedule;
mod store;

use std::path::Path;
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Result, ensure};
use clap::{Parser, Subcommand};
use serde_json::Value;

/// Fast read-path CLI for the roster predictor SQLite database.
///
/// Mirrors the FastAPI backend's JSON shapes (src/api/main.py) but reads the
/// database directly: no Python, no FastAPI, no pandas import cost.
#[derive(Parser)]
#[command(name = "roster", version, about)]
struct Cli {
    /// Path to the SQLite database
    #[arg(long, global = true, default_value = "data/predictor.db")]
    db: PathBuf,

    /// Project root used to locate data/static_predictions.json and
    /// data/models/backtest_summary.json
    #[arg(long, global = true, default_value = ".")]
    root: PathBuf,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Full dashboard payload (same JSON as GET /dashboard)
    Dashboard {
        /// Write to a file instead of stdout
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Write the static predictions export (compact JSON; drop-in replacement
    /// for scripts/export_static_predictions.py)
    ExportStatic {
        /// Output path (default: <root>/data/static_predictions.json)
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Top predictions (GET /predictions)
    Predictions {
        /// 1..=500
        #[arg(long, default_value_t = 50)]
        limit: i64,
        /// One of: expected_value_per_card, predicted_ovr_delta,
        /// upgrade_probability, downgrade_probability
        #[arg(long, default_value = "expected_value_per_card")]
        sort: String,
    },
    /// Search players by name substring (GET /player-search)
    Search {
        query: String,
    },
    /// Full detail for one card (GET /player/{uuid})
    Player {
        uuid: String,
    },
    /// Attribute-change history for one card (GET /player-history/{uuid})
    History {
        uuid: String,
        /// 1..=30
        #[arg(long, default_value_t = 8)]
        limit: i64,
    },
    /// Per-attribute rating-change trend for an MLB ID (GET /player-trend/{mlb_id})
    Trend {
        mlb_id: i64,
    },
    /// Recent attribute changes across all cards (GET /history/changes)
    Changes {
        /// 1..=1000
        #[arg(long, default_value_t = 100)]
        limit: i64,
    },
    /// Last/next monthly attribute update (GET /update-status)
    Status,
    /// Backtest/model summary (GET /accuracy)
    Accuracy,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err:#}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    let conn = store::open_readonly(&cli.db)?;

    match cli.command {
        Command::Dashboard { out } => {
            let value = store::dashboard(&conn, &cli.root)?;
            emit(&value, out.as_deref(), true)?;
        }
        Command::ExportStatic { out } => {
            let value = store::dashboard(&conn, &cli.root)?;
            let path = out.unwrap_or_else(|| cli.root.join("data").join("static_predictions.json"));
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            // Compact separators, like the Python export's json.dumps(separators=(",", ":")).
            std::fs::write(&path, serde_json::to_vec(&value)?)?;
            let count = value.get("count").and_then(Value::as_i64).unwrap_or(0);
            eprintln!("[export-static] wrote {count} predictions to {}", path.display());
        }
        Command::Predictions { limit, sort } => {
            ensure!(limit >= 1 && limit <= 500, "limit must be between 1 and 500");
            emit(&store::top_predictions(&conn, limit, &sort)?, None, true)?;
        }
        Command::Search { query } => {
            ensure!(!query.is_empty(), "query must not be empty");
            emit(&store::search_players(&conn, &query)?, None, true)?;
        }
        Command::Player { uuid } => {
            emit(&store::player_detail(&conn, &uuid)?, None, true)?;
        }
        Command::History { uuid, limit } => {
            ensure!(limit >= 1 && limit <= 30, "limit must be between 1 and 30");
            emit(&store::player_history(&conn, &uuid, limit)?, None, true)?;
        }
        Command::Trend { mlb_id } => {
            emit(&store::player_trend(&conn, mlb_id)?, None, true)?;
        }
        Command::Changes { limit } => {
            ensure!(limit >= 1 && limit <= 1000, "limit must be between 1 and 1000");
            emit(&store::historical_changes(&conn, limit)?, None, true)?;
        }
        Command::Status => {
            emit(&schedule::update_status(&conn, None), None, true)?;
        }
        Command::Accuracy => {
            emit(&store::accuracy(&cli.root), None, true)?;
        }
    }
    Ok(())
}

fn emit(value: &Value, out: Option<&Path>, pretty: bool) -> Result<()> {
    let text = if pretty {
        serde_json::to_string_pretty(value)?
    } else {
        serde_json::to_string(value)?
    };
    match out {
        Some(path) => {
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            std::fs::write(path, text)?;
        }
        None => println!("{text}"),
    }
    Ok(())
}