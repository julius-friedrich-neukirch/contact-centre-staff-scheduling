"""Data retrieval: live DOSM open-data API with CSV fallback, plus the raw project files.

DOSM / data.gov.my endpoints used (no API key needed):
  * ``wages_occupation`` - Salaries & Wages Survey, median wage by occupation (labour cost)
  * ``lfs_month``        - Labour Force Survey (labour-market tightness)

If the API cannot be reached the committed copies in ``data/raw/`` are used, so the project
still runs offline. The source actually used is recorded and shown on the dashboard.
"""
from __future__ import annotations

import logging

import pandas as pd
import requests

from .config import DOSM_API, RAW_DIR

log = logging.getLogger(__name__)
TIMEOUT_SEC = 20


def _fetch_dosm(dataset_id: str, **params) -> pd.DataFrame:
    """Fetch one DOSM data-catalogue dataset as a DataFrame (raises on any failure)."""
    resp = requests.get(DOSM_API, params={"id": dataset_id, **params}, timeout=TIMEOUT_SEC)
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, list) or not data:
        raise ValueError(f"unexpected response for {dataset_id}: {str(data)[:200]}")
    return pd.DataFrame(data)


def fetch_wages(use_api: bool = True) -> tuple[pd.DataFrame, str]:
    """Median/mean monthly wage by occupation, both sexes (RM/month).

    Returns:
        (DataFrame with columns year, occupation, recipients_000, wages_mean, wages_median,
         source label "api" or "csv")
    """
    if use_api:
        try:
            df = _fetch_dosm("wages_occupation")
            df = df[df["sex"] == "both"].copy()
            df["year"] = pd.to_datetime(df["date"]).dt.year
            df = df.rename(columns={"recipients": "recipients_000"})
            df = df[["year", "occupation", "recipients_000", "wages_mean", "wages_median"]]
            return df.sort_values(["year", "occupation"]).reset_index(drop=True), "api"
        except Exception as exc:  # network down, API changed, ...
            log.warning("DOSM wages API failed (%s); using CSV fallback", exc)
    return pd.read_csv(RAW_DIR / "dosm_wages_by_occupation.csv"), "csv"


def fetch_labour_force(use_api: bool = True) -> tuple[pd.DataFrame, str]:
    """Monthly unemployment and participation rate (%) from 2018 onwards."""
    if use_api:
        try:
            df = _fetch_dosm("lfs_month")
            df["month"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m")
            df = df.rename(columns={"u_rate": "unemployment_rate", "p_rate": "participation_rate"})
            df = df[df["month"] >= "2018-01"][["month", "unemployment_rate", "participation_rate"]]
            return df.sort_values("month").reset_index(drop=True), "api"
        except Exception as exc:
            log.warning("DOSM labour-force API failed (%s); using CSV fallback", exc)
    return pd.read_csv(RAW_DIR / "dosm_labour_force_monthly.csv"), "csv"


def load_raw_files() -> dict[str, pd.DataFrame]:
    """Load the project's own raw CSVs (synthetic operations data, holidays, policy)."""
    return {
        "raw_hourly": pd.read_csv(RAW_DIR / "contact_centre_hourly_raw.csv"),
        "agents": pd.read_csv(RAW_DIR / "agents.csv"),
        "shift_templates": pd.read_csv(RAW_DIR / "shift_templates.csv"),
        "cost_parameters": pd.read_csv(RAW_DIR / "cost_parameters.csv"),
        "holidays": pd.read_csv(RAW_DIR / "kl_public_holidays_2025_2026.csv"),
    }


def retrieve_all(use_api: bool = True) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Load every input. Returns (tables, sources) where ``sources`` logs where each came from."""
    tables = load_raw_files()
    sources = []
    for name, fetch in [("dosm_wages", fetch_wages), ("dosm_labour_force", fetch_labour_force)]:
        df, src = fetch(use_api)
        tables[name] = df
        sources.append({"table": name, "source": src, "rows": len(df),
                        "retrieved_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")})
    for name in ["raw_hourly", "agents", "shift_templates", "cost_parameters", "holidays"]:
        sources.append({"table": name, "source": "csv", "rows": len(tables[name]),
                        "retrieved_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")})
    return tables, pd.DataFrame(sources)


def clerical_wage_cost(wages: pd.DataFrame, on_cost: float = 1.15, paid_hours_per_month: float = 208) -> dict:
    """Derive the full-time loaded hourly cost from the latest DOSM clerical median wage.

    This is the cross-check that ties the synthetic agent costs to official statistics:
    median x 1.15 employer on-costs (EPF 13% + SOCSO/EIS) / (26 days x 8 h).
    """
    clerical = wages[wages["occupation"] == "clerical"].sort_values("year")
    latest = clerical.iloc[-1]
    return {
        "year": int(latest["year"]),
        "median_monthly_rm": float(latest["wages_median"]),
        "loaded_hourly_rm": float(latest["wages_median"]) * on_cost / paid_hours_per_month,
    }


def clerical_wage_growth(wages: pd.DataFrame, years: int = 10) -> dict:
    """Yearly growth of the DOSM clerical median wage: latest year and ``years``-year average."""
    med = wages[wages["occupation"] == "clerical"].set_index("year")["wages_median"].astype(float)
    last = int(med.index.max())
    return {
        "latest": float(med[last] / med[last - 1] - 1),
        "average": float((med[last] / med[last - years]) ** (1 / years) - 1),
    }
