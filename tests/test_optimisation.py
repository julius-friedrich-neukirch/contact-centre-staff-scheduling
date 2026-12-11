"""Integer-programming roster: feasibility and constraint checks on one real week."""
import pandas as pd
import pytest

from src import cleaning, optimisation
from src.config import RAW_DIR, load_policy

WEEK = "2026-03-02"


@pytest.fixture(scope="module")
def solved():
    clean, _, _ = cleaning.clean_hourly(pd.read_csv(RAW_DIR / "contact_centre_hourly_raw.csv"))
    shifts = pd.read_csv(RAW_DIR / "shift_templates.csv")
    wf = optimisation.Workforce.from_agents(pd.read_csv(RAW_DIR / "agents.csv"))
    policy = load_policy()
    wk = clean[clean["date"].isin(optimisation.week_dates(WEEK))]
    req = optimisation.add_requirement(wk, "calls_offered", "avg_handle_time_sec", policy)
    sol = optimisation.solve_week(req[["date", "hour", "req_rostered"]], shifts, policy, wf)
    return req, sol, shifts, policy, wf


def test_status_optimal(solved):
    _, sol, *_ = solved
    assert sol["status"] == "Optimal"


def test_coverage_meets_requirement_minus_shortfall(solved):
    req, sol, *_ = solved
    m = req.merge(sol["coverage"], on=["date", "hour"])
    gap = (m["req_rostered"] - m["rostered"]).clip(lower=0).sum()
    assert gap <= sol["shortfall_agent_hours"] + 1e-6


def test_policy_constraints(solved):
    _, sol, shifts, policy, wf = solved
    assert sol["pt_hours_share"] <= policy.max_pt_share + 1e-6
    contract = dict(zip(shifts["shift_id"], shifts["contract"]))
    s = sol["shifts"].assign(contract=lambda d: d["shift_id"].map(contract))
    daily = s.groupby(["date", "contract"])["agents"].sum().unstack()
    assert (daily["full_time"] <= wf.n_ft).all() and (daily["part_time"] <= wf.n_pt).all()
    assert sol["ft_shifts"] <= wf.n_ft * policy.ft_shifts_per_week


def test_break_hour_not_covered():
    shifts = pd.read_csv(RAW_DIR / "shift_templates.csv")
    cov = optimisation.coverage_matrix(shifts)
    assert cov.at["FT_E", 12] == 0 and cov.at["FT_E", 11] == 1 and cov.at["FT_E", 17] == 0
    assert cov.loc["FT_M"].sum() == 8                   # 9 h span minus 1 h unpaid break


def test_cheaper_than_legacy_with_better_service(solved):
    req, sol, shifts, policy, wf = solved
    _, legacy = optimisation.legacy_week(req, policy, wf)
    rostered = req[["date", "hour"]].merge(sol["coverage"], on=["date", "hour"])["rostered"]
    rostered.index = req.index
    scored = optimisation.score_on_actuals(req, rostered, policy)
    assert sol["cost_rm"] < legacy["cost_rm"]
    assert scored["meets_sl"].mean() >= 0.95
