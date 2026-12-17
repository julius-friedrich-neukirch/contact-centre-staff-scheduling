"""Cleaning invariants on the real raw file."""
import pandas as pd
import pytest

from src import cleaning
from src.config import OPEN_HOURS, RAW_DIR, SELECT_TRAIN_END


@pytest.fixture(scope="module")
def cleaned():
    raw = pd.read_csv(RAW_DIR / "contact_centre_hourly_raw.csv")
    return raw, *cleaning.clean_hourly(raw)


def test_planted_issues_found(cleaned):
    _, _, log, _ = cleaned
    found = dict(zip(log["check"], log["issues_found"]))
    assert found["Exact duplicate rows"] == 25
    assert found["Missing calls_offered"] == 56
    assert found["AHT above 1000 s (unit error x60)"] == 28


def test_no_duplicates_or_missing(cleaned):
    _, clean, _, _ = cleaned
    assert not clean.duplicated(subset=["datetime"]).any()
    assert clean["calls_offered"].notna().all()
    assert len(clean) == 9391 - 25


def test_complete_hourly_grid(cleaned):
    _, clean, _, _ = cleaned
    assert set(clean["hour"]) == set(OPEN_HOURS)
    assert clean.groupby("date").size().eq(len(OPEN_HOURS)).all()


def test_aht_in_range(cleaned):
    _, clean, _, _ = cleaned
    assert clean["avg_handle_time_sec"].between(150, 600).all()


def test_imputed_values_are_plausible(cleaned):
    _, clean, _, _ = cleaned
    # an imputed hour should look like the observed hours of the same type
    imp = clean[clean["calls_imputed"] == 1]
    typical = clean[clean["calls_imputed"] == 0].groupby("hour")["calls_offered"].quantile([0.0, 1.0]).unstack()
    for r in imp.itertuples():
        assert typical.loc[r.hour, 0.0] * 0.5 <= r.calls_offered <= typical.loc[r.hour, 1.0] * 1.5


def test_imputation_profile_ignores_later_data(cleaned):
    _, clean, _, _ = cleaned
    later = clean.copy()
    later.loc[later["date"] > SELECT_TRAIN_END, "calls_offered"] = 1
    pd.testing.assert_series_equal(cleaning.intraday_profile(clean), cleaning.intraday_profile(later))
