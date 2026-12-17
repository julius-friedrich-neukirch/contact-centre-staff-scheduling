"""SQLite storage through Python's built-in ``sqlite3`` module.

The schema is written out explicitly below so that it can be shown in the report. Every
pipeline stage writes its output here, and the dashboard reads only from this database.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from .config import DB_PATH

SCHEMA = """
-- provenance -------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS data_sources (
    table_name TEXT PRIMARY KEY, source TEXT, rows INTEGER, retrieved_at TEXT);

-- inputs -------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS raw_hourly (
    datetime TEXT, date TEXT, hour INTEGER, day_of_week TEXT, is_weekend INTEGER,
    is_public_holiday INTEGER, holiday_name TEXT, is_post_holiday INTEGER,
    billing_window INTEGER, bill_due_window INTEGER, campaign_or_incident INTEGER,
    calls_offered REAL, avg_handle_time_sec REAL, agents_on_floor INTEGER,
    service_level_20s REAL, calls_abandoned INTEGER);
CREATE TABLE IF NOT EXISTS clean_hourly (
    datetime TEXT PRIMARY KEY, date TEXT NOT NULL, hour INTEGER NOT NULL, day_of_week TEXT,
    is_weekend INTEGER, is_public_holiday INTEGER, holiday_name TEXT, is_post_holiday INTEGER,
    billing_window INTEGER, bill_due_window INTEGER, campaign_or_incident INTEGER,
    calls_offered INTEGER NOT NULL, avg_handle_time_sec REAL NOT NULL,
    agents_on_floor INTEGER, service_level_20s REAL, calls_abandoned INTEGER,
    aht_corrected INTEGER, calls_imputed INTEGER);
CREATE INDEX IF NOT EXISTS ix_clean_date ON clean_hourly(date);
CREATE TABLE IF NOT EXISTS holidays (date TEXT PRIMARY KEY, holiday_name TEXT);
CREATE TABLE IF NOT EXISTS agents (
    agent_id TEXT PRIMARY KEY, contract TEXT, skill_level TEXT, monthly_base_rm REAL,
    loaded_hourly_cost_rm REAL, max_hours_per_week INTEGER, weekend_available INTEGER,
    evening_available INTEGER, tenure_months INTEGER);
CREATE TABLE IF NOT EXISTS shift_templates (
    shift_id TEXT PRIMARY KEY, contract TEXT, start_hour INTEGER, end_hour INTEGER,
    unpaid_break_hour REAL, paid_hours INTEGER);
CREATE TABLE IF NOT EXISTS cost_parameters (parameter TEXT PRIMARY KEY, value REAL, note TEXT);
CREATE TABLE IF NOT EXISTS dosm_wages (
    year INTEGER, occupation TEXT, recipients_000 REAL, wages_mean REAL, wages_median REAL,
    PRIMARY KEY (year, occupation));
CREATE TABLE IF NOT EXISTS dosm_labour_force (
    month TEXT PRIMARY KEY, unemployment_rate REAL, participation_rate REAL);

-- cleaning -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS data_quality_log (
    step INTEGER PRIMARY KEY, "check" TEXT, issues_found INTEGER, action TEXT,
    rows_before INTEGER, rows_after INTEGER);
CREATE TABLE IF NOT EXISTS data_quality_fixes (
    datetime TEXT, "column" TEXT, old_value REAL, new_value REAL, method TEXT);

-- model 1: forecasting -----------------------------------------------------------------
CREATE TABLE IF NOT EXISTS forecasts (
    datetime TEXT, date TEXT, hour INTEGER, model TEXT, split TEXT,
    actual_calls REAL, forecast_calls REAL, PRIMARY KEY (datetime, model));
CREATE TABLE IF NOT EXISTS forecast_metrics (
    model TEXT, scope TEXT, mae REAL, rmse REAL, mape REAL, bias REAL,
    PRIMARY KEY (model, scope));
CREATE TABLE IF NOT EXISTS demand_effects (
    feature TEXT PRIMARY KEY, multiplier REAL, ci_low REAL, ci_high REAL, p_value REAL);
CREATE TABLE IF NOT EXISTS aht_profile (hour INTEGER PRIMARY KEY, aht_forecast_sec REAL);
CREATE TABLE IF NOT EXISTS model_choice (model TEXT, mape REAL, validation_mape REAL);
CREATE TABLE IF NOT EXISTS workforce (
    n_ft INTEGER, n_pt INTEGER, ft_rate REAL, pt_rate REAL, ft_weekly_salary REAL,
    dosm_year INTEGER, dosm_clerical_median_rm REAL, dosm_loaded_hourly_rm REAL,
    dosm_growth_latest REAL, dosm_growth_average REAL);

-- model 2: Erlang C staffing requirement ---------------------------------------------
CREATE TABLE IF NOT EXISTS requirements (
    datetime TEXT, date TEXT, hour INTEGER, basis TEXT, calls REAL, aht_sec REAL,
    req_productive INTEGER, req_rostered INTEGER, PRIMARY KEY (datetime, basis));

-- model 3: integer-programming roster and its evaluation --------------------------------
CREATE TABLE IF NOT EXISTS roster_shifts (
    week_start TEXT, scenario TEXT, date TEXT, shift_id TEXT, agents INTEGER,
    PRIMARY KEY (week_start, scenario, date, shift_id));
CREATE TABLE IF NOT EXISTS roster_hourly (
    week_start TEXT, scenario TEXT, datetime TEXT, date TEXT, hour INTEGER,
    actual_calls INTEGER, actual_aht_sec REAL, planned_requirement INTEGER,
    rostered INTEGER, productive INTEGER, service_level REAL, meets_sl INTEGER,
    abandoned REAL, PRIMARY KEY (week_start, scenario, datetime));
CREATE TABLE IF NOT EXISTS roster_weekly (
    week_start TEXT, scenario TEXT, status TEXT, cost_rm REAL, paid_hours REAL,
    ft_shifts INTEGER, pt_shifts INTEGER, pt_hours_share REAL, shortfall_agent_hours REAL,
    hours_meeting_sl_pct REAL, calls INTEGER, abandoned REAL, abandon_cost_rm REAL,
    solve_sec REAL, PRIMARY KEY (week_start, scenario));

-- what-if: cost vs service-level frontier ---------------------------------------------
CREATE TABLE IF NOT EXISTS whatif_frontier (
    sl_target REAL, weeks INTEGER, cost_rm REAL, hours_meeting_target_pct REAL,
    hours_meeting_80_pct REAL, abandoned REAL, PRIMARY KEY (sl_target));
CREATE TABLE IF NOT EXISTS buffer_sensitivity (
    forecast_buffer REAL PRIMARY KEY, weeks INTEGER, cost_rm REAL,
    hours_meeting_sl_pct REAL, abandoned REAL);

-- what-if: how full-timers are paid, and what DOSM wage data does to the labour cost ----
CREATE TABLE IF NOT EXISTS pay_model_scenarios (
    pay_model TEXT, roster TEXT, weeks INTEGER, cost_rm REAL, hours_meeting_sl_pct REAL,
    abandoned REAL, abandon_cost_rm REAL, ft_shifts_per_week REAL, pt_shifts_per_week REAL,
    PRIMARY KEY (pay_model, roster));
CREATE TABLE IF NOT EXISTS wage_scenarios (
    scenario TEXT, roster TEXT, ft_rate REAL, pt_rate REAL, wage_growth REAL, weeks INTEGER,
    cost_rm REAL, PRIMARY KEY (scenario, roster));
"""


@contextmanager
def connect(path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open a sqlite3 connection, commit on success and always close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def create_schema(conn: sqlite3.Connection) -> None:
    """Create every table and index (idempotent)."""
    conn.executescript(SCHEMA)


def reset_database(path: Path = DB_PATH) -> None:
    """Delete the database file and recreate an empty schema."""
    if path.exists():
        path.unlink()
    with connect(path) as conn:
        create_schema(conn)


def _to_python(value):
    """Convert numpy/pandas scalars to types sqlite3 can store."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (pd.Timestamp,)):
        return value.strftime("%Y-%m-%d %H:%M")
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, str) and value == "":
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def table_columns(conn: sqlite3.Connection, table: str) -> list[str]:
    """Column names of an existing table."""
    return [row[1] for row in conn.execute(f'PRAGMA table_info("{table}")')]


def write_table(conn: sqlite3.Connection, table: str, df: pd.DataFrame, replace: bool = True) -> int:
    """Insert a DataFrame into an existing table with ``executemany``.

    Only the table's own columns are written; a missing column raises ``KeyError`` so that a
    schema mismatch is caught early. With ``replace=True`` the table is emptied first.
    """
    cols = table_columns(conn, table)
    if not cols:
        raise KeyError(f"table {table} does not exist")
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"{table}: DataFrame lacks columns {missing}")
    if replace:
        conn.execute(f'DELETE FROM "{table}"')
    quoted = ", ".join(f'"{c}"' for c in cols)
    marks = ", ".join("?" for _ in cols)
    rows = [tuple(_to_python(v) for v in rec) for rec in df[cols].itertuples(index=False, name=None)]
    conn.executemany(f'INSERT OR REPLACE INTO "{table}" ({quoted}) VALUES ({marks})', rows)
    return len(rows)


def read_sql(query: str, params: tuple = (), path: Path = DB_PATH) -> pd.DataFrame:
    """Run a SELECT and return a DataFrame."""
    with connect(path) as conn:
        return pd.read_sql_query(query, conn, params=params)


def read_table(table: str, path: Path = DB_PATH) -> pd.DataFrame:
    """Read a whole table."""
    return read_sql(f'SELECT * FROM "{table}"', path=path)
