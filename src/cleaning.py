"""Cleaning and validation of the hourly contact-centre data, with a data-quality log.

Rows are repaired, not dropped, because the forecaster and the optimiser need a complete
hourly series (14 open hours x every day). Every fix is written to the data-quality log.
"""
from __future__ import annotations

import pandas as pd

from .config import OPEN_HOURS, SELECT_TRAIN_END

AHT_UNIT_ERROR_THRESHOLD = 1000      # seconds; real AHT is about 235-450 s
AHT_VALID_RANGE = (150, 600)         # plausibility range after cleaning


def _log(entries: list, check: str, found: int, action: str, before: int, after: int) -> None:
    entries.append({"step": len(entries) + 1, "check": check, "issues_found": int(found),
                    "action": action, "rows_before": int(before), "rows_after": int(after)})


def intraday_profile(df: pd.DataFrame, fit_end: str = SELECT_TRAIN_END) -> pd.Series:
    """Average share of a day's calls that arrives in each hour (sums to 1).

    Only rows up to ``fit_end`` are used, so nothing from the validation or test period leaks
    into the imputed values.
    """
    ok = df[df["date"] <= fit_end].dropna(subset=["calls_offered"])
    daily = ok.groupby("date")["calls_offered"].transform("sum")
    share = (ok["calls_offered"] / daily).groupby(ok["hour"]).mean()
    return share / share.sum()


def impute_calls(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Impute missing ``calls_offered``.

    Method: scale the same day's observed calls by the intraday profile, i.e.
    ``imputed = observed_calls_that_day * share(hour) / share(observed hours)``.
    Using the same day keeps holiday, campaign and billing effects in the estimate, which a
    plain neighbouring-week average would miss. If a whole day were missing, the fallback is
    the mean of the same weekday and hour one and two weeks before and after.

    Returns:
        (imputed calls series, method label per imputed row)
    """
    calls = df["calls_offered"].copy()
    method = pd.Series("", index=df.index)
    share = intraday_profile(df)
    missing = calls.isna()
    for idx in df.index[missing]:
        day = df.loc[df["date"] == df.at[idx, "date"]]
        observed = day.dropna(subset=["calls_offered"])
        if len(observed) >= 7:
            est = observed["calls_offered"].sum() * share[df.at[idx, "hour"]] / share[observed["hour"]].sum()
            method[idx] = "same-day intraday profile"
        else:
            ts = pd.Timestamp(df.at[idx, "date"])
            neighbours = [(ts + pd.Timedelta(weeks=k)).strftime("%Y-%m-%d") for k in (-2, -1, 1, 2)]
            nb = df[(df["date"].isin(neighbours)) & (df["hour"] == df.at[idx, "hour"])]
            est = nb["calls_offered"].mean()
            method[idx] = "neighbouring-weeks mean"
        calls[idx] = round(est)
    return calls, method[missing]


def clean_hourly(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Clean the raw hourly file.

    Returns:
        clean: complete, de-duplicated hourly data with fixed AHT and imputed calls, plus
               ``calls_imputed`` / ``aht_corrected`` flags.
        dq_log: one row per check (issues found, action, row counts before/after).
        fixes: the individual rows that were changed (for the dashboard's audit table).
    """
    entries: list[dict] = []
    fixes = []
    df = raw.copy()
    n0 = len(df)

    # 1. exact duplicate rows (double export)
    dup = df.duplicated()
    df = df[~dup].reset_index(drop=True)
    _log(entries, "Exact duplicate rows", dup.sum(), "Dropped duplicate copies", n0, len(df))

    # 2. duplicate timestamps that are not exact copies (should be none)
    dup_ts = df.duplicated(subset=["datetime"], keep="first")
    df = df[~dup_ts].reset_index(drop=True)
    _log(entries, "Duplicate timestamps with conflicting values", dup_ts.sum(),
         "Kept first record", len(df) + dup_ts.sum(), len(df))

    # 3. completeness of the hourly grid
    dates = pd.date_range(df["date"].min(), df["date"].max(), freq="D").strftime("%Y-%m-%d")
    grid = pd.MultiIndex.from_product([dates, OPEN_HOURS], names=["date", "hour"])
    missing_slots = len(grid.difference(pd.MultiIndex.from_frame(df[["date", "hour"]])))
    _log(entries, "Missing hourly intervals (date x open hour)", missing_slots,
         "None missing - no action" if missing_slots == 0 else "Reported", len(df), len(df))

    # 4. wrong AHT unit: minutes stored as seconds x 60
    bad_aht = df["avg_handle_time_sec"] > AHT_UNIT_ERROR_THRESHOLD
    for idx in df.index[bad_aht]:
        fixes.append({"datetime": df.at[idx, "datetime"], "column": "avg_handle_time_sec",
                      "old_value": df.at[idx, "avg_handle_time_sec"],
                      "new_value": round(df.at[idx, "avg_handle_time_sec"] / 60, 1),
                      "method": "unit error: divided by 60"})
    df["aht_corrected"] = bad_aht.astype(int)
    df.loc[bad_aht, "avg_handle_time_sec"] = (df.loc[bad_aht, "avg_handle_time_sec"] / 60).round(1)
    _log(entries, f"AHT above {AHT_UNIT_ERROR_THRESHOLD} s (unit error x60)", bad_aht.sum(),
         "Divided by 60", len(df), len(df))

    # 5. missing calls_offered (logging outage)
    miss = df["calls_offered"].isna()
    imputed, method = impute_calls(df)
    for idx in df.index[miss]:
        fixes.append({"datetime": df.at[idx, "datetime"], "column": "calls_offered",
                      "old_value": None, "new_value": float(imputed[idx]), "method": method[idx]})
    df["calls_imputed"] = miss.astype(int)
    df["calls_offered"] = imputed.astype(int)
    _log(entries, "Missing calls_offered", miss.sum(), "Imputed (same-day intraday profile)",
         len(df), len(df))

    # 6. validation of ranges (after the fixes these should all be zero)
    aht_out = ~df["avg_handle_time_sec"].between(*AHT_VALID_RANGE)
    _log(entries, f"AHT outside {AHT_VALID_RANGE[0]}-{AHT_VALID_RANGE[1]} s after fix", aht_out.sum(),
         "Validation check", len(df), len(df))
    neg = (df["calls_offered"] < 0).sum() + (df["calls_abandoned"] < 0).sum()
    _log(entries, "Negative call counts", neg, "Validation check", len(df), len(df))
    sl_out = (~df["service_level_20s"].between(0, 1)).sum()
    _log(entries, "Service level outside 0-1", sl_out, "Validation check", len(df), len(df))
    nan_left = int(df.drop(columns=["holiday_name"]).isna().sum().sum())
    _log(entries, "Remaining missing values (excl. holiday_name)", nan_left, "Validation check",
         len(df), len(df))

    df["holiday_name"] = df["holiday_name"].fillna("")
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)
    return df, pd.DataFrame(entries), pd.DataFrame(fixes)
