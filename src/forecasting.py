"""Model 1: hourly call-volume forecasting.

Model selection: fit on Jan-Sep 2025, compare on Oct-Dec 2025 (validation). The chosen model is
then refitted on all of 2025 and scored once on Jan-Oct 2026, which plays no part in the choice.
Three methods are compared:

* ``seasonal_naive``   baseline: same hour one week earlier.
* ``holt_winters``     Holt-Winters (additive damped trend, multiplicative weekly season) on
                       daily totals, re-estimated every week with all data up to the Sunday
                       before (rolling origin, 1-7 days ahead), split into hours with the
                       2025 intraday profile.
* ``poisson_glm``      Poisson regression (log link) of hourly calls on calendar features:
                       hour, weekday, public holiday, day after a holiday, billing window,
                       bill-due window, campaign day and a linear trend. Trained once on 2025.

Calendar features are known in advance: holidays are gazetted, billing dates are fixed and
campaigns are planned by Marketing. Unplanned outages would not be known; the data treats
all ``campaign_or_incident`` days as planned, which is stated as a limitation.

The roster uses a 1-week planning horizon, so a forecast is needed at most 7 days ahead.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .config import SELECT_TRAIN_END, TEST_START, TRAIN_END, VALID_START

MODEL_LABELS = {
    "seasonal_naive": "Seasonal naive (same hour last week)",
    "holt_winters": "Holt-Winters daily + hourly profile",
    "poisson_glm": "Poisson regression on calendar features",
}
GLM_FORMULA = ("calls_offered ~ C(hour) + C(dow) + is_public_holiday + is_post_holiday"
               " + billing_window + bill_due_window + campaign_or_incident + t")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add model features: weekday number and a trend in months since Jan 2025."""
    out = df.copy()
    dt = pd.to_datetime(out["date"])
    out["dow"] = dt.dt.dayofweek
    out["t"] = (dt - pd.Timestamp("2025-01-01")).dt.days / 30.44
    return out


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train (2025) / test (2026) split."""
    return df[df["date"] <= TRAIN_END].copy(), df[df["date"] >= TEST_START].copy()


def hourly_profile(train: pd.DataFrame) -> pd.Series:
    """Share of daily calls by hour, from the training data."""
    by_hour = train.groupby("hour")["calls_offered"].sum()
    return by_hour / by_hour.sum()


def seasonal_naive(df: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    """Forecast = actual calls in the same hour seven days earlier."""
    s = df.set_index("datetime")["calls_offered"]
    lagged = s.shift(freq=pd.Timedelta(days=7))
    return pd.Series(lagged.reindex(test["datetime"]).values, index=test.index, dtype=float)


def holt_winters(df: pd.DataFrame, test: pd.DataFrame, profile: pd.Series) -> pd.Series:
    """Rolling weekly Holt-Winters forecast of daily totals, split by the hourly profile."""
    daily = df.groupby("date")["calls_offered"].sum()
    daily.index = pd.to_datetime(daily.index)
    daily = daily.asfreq("D")
    test_days = pd.to_datetime(sorted(test["date"].unique()))
    # forecast origins: the first test day, then every Monday
    origins = [test_days[0]] + [d for d in test_days[1:] if d.dayofweek == 0]
    preds = {}
    for i, origin in enumerate(origins):
        end = origins[i + 1] if i + 1 < len(origins) else test_days[-1] + pd.Timedelta(days=1)
        horizon = (end - origin).days
        history = daily[daily.index < origin]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ExponentialSmoothing(history, trend="add", damped_trend=True,
                                       seasonal="mul", seasonal_periods=7).fit(optimized=True)
        fc = fit.forecast(horizon)
        for day, val in zip(pd.date_range(origin, periods=horizon), fc.values):
            preds[day.strftime("%Y-%m-%d")] = val
    daily_fc = test["date"].map(preds)
    return daily_fc * test["hour"].map(profile)


def fit_poisson_glm(train: pd.DataFrame):
    """Fit the Poisson calendar regression (statsmodels GLM, Pearson-scaled std. errors)."""
    return smf.glm(GLM_FORMULA, data=train, family=sm.families.Poisson()).fit(scale="X2")


def glm_effects(fit) -> pd.DataFrame:
    """Multiplicative effect of each calendar feature with a 95% confidence interval."""
    names = {
        "is_public_holiday": "Public holiday", "is_post_holiday": "Day after a holiday",
        "billing_window": "Billing window (days 1-5)", "bill_due_window": "Bill-due window (days 20-22)",
        "campaign_or_incident": "Campaign / incident day", "t": "Trend (per month)",
        "C(dow)[T.1]": "Tuesday vs Monday", "C(dow)[T.2]": "Wednesday vs Monday",
        "C(dow)[T.3]": "Thursday vs Monday", "C(dow)[T.4]": "Friday vs Monday",
        "C(dow)[T.5]": "Saturday vs Monday", "C(dow)[T.6]": "Sunday vs Monday",
    }
    ci = fit.conf_int()
    rows = [{"feature": label, "multiplier": float(np.exp(fit.params[k])),
             "ci_low": float(np.exp(ci.loc[k, 0])), "ci_high": float(np.exp(ci.loc[k, 1])),
             "p_value": float(fit.pvalues[k])}
            for k, label in names.items()]
    return pd.DataFrame(rows)


def metrics(actual: pd.Series, forecast: pd.Series) -> dict[str, float]:
    """MAE, RMSE, MAPE (%) and bias (mean forecast - actual)."""
    err = forecast - actual
    nz = actual > 0
    return {
        "mae": float(err.abs().mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "mape": float((err[nz].abs() / actual[nz]).mean() * 100),
        "bias": float(err.mean()),
    }


def predict_all(df: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame) -> tuple[dict[str, pd.Series], object]:
    """Fit the three models on ``train`` and forecast ``test``. Returns (forecasts, fitted GLM)."""
    glm = fit_poisson_glm(train)
    return {
        "seasonal_naive": seasonal_naive(df, test),
        "holt_winters": holt_winters(df, test, hourly_profile(train)),
        "poisson_glm": pd.Series(glm.predict(test), index=test.index),
    }, glm


def validate_models(df: pd.DataFrame) -> pd.DataFrame:
    """Score every model on Oct-Dec 2025 after fitting on Jan-Sep 2025 (used to pick the model)."""
    train = df[df["date"] <= SELECT_TRAIN_END]
    valid = df[(df["date"] >= VALID_START) & (df["date"] <= TRAIN_END)]
    preds, _ = predict_all(df[df["date"] <= TRAIN_END], train, valid)
    return pd.DataFrame([{"model": m, "scope": "validation", **metrics(valid["calls_offered"], fc)}
                         for m, fc in preds.items()])


def run_forecasts(clean: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Choose the model on the validation period, refit on 2025 and score on the 2026 test period.

    Returns a dict with ``forecasts`` (long format), ``metrics`` (validation, then test:
    overall, daily totals and per hour), ``effects`` (GLM multipliers), ``aht_profile`` (forecast AHT by hour) and
    ``best_model`` (one-row frame with the model chosen for rostering).
    """
    df = add_features(clean)
    train, test = split(df)
    validation = validate_models(df)
    best = validation.set_index("model")["mape"].idxmin()      # the test period is not used here
    preds, glm = predict_all(df, train, test)

    long = []
    rows = validation.to_dict("records")
    for model, fc in preds.items():
        part = test[["datetime", "date", "hour", "calls_offered"]].rename(columns={"calls_offered": "actual_calls"})
        part = part.assign(model=model, split="test", forecast_calls=fc.values)
        long.append(part)
        rows.append({"model": model, "scope": "overall", **metrics(part["actual_calls"], part["forecast_calls"])})
        day = part.groupby("date")[["actual_calls", "forecast_calls"]].sum()
        rows.append({"model": model, "scope": "daily_total", **metrics(day["actual_calls"], day["forecast_calls"])})
        for h, g in part.groupby("hour"):
            rows.append({"model": model, "scope": f"hour_{h:02d}", **metrics(g["actual_calls"], g["forecast_calls"])})
    forecasts = pd.concat(long, ignore_index=True)
    forecasts["datetime"] = pd.to_datetime(forecasts["datetime"]).dt.strftime("%Y-%m-%d %H:%M")
    met = pd.DataFrame(rows)

    overall = met[met["scope"] == "overall"].set_index("model")
    aht = train.groupby("hour")["avg_handle_time_sec"].mean().rename("aht_forecast_sec").reset_index()
    return {
        "forecasts": forecasts,
        "metrics": met,
        "effects": glm_effects(glm),
        "aht_profile": aht,
        "best_model": pd.DataFrame([{
            "model": best, "mape": overall.loc[best, "mape"],
            "validation_mape": validation.set_index("model").loc[best, "mape"]}]),
    }
