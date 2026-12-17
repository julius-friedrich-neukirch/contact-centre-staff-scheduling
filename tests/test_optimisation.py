"""Integer-programming roster: feasibility and constraint checks on one real week."""
from dataclasses import replace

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


def test_fixed_salary_pays_contract_hours(solved):
    req, _, shifts, policy, wf = solved
    salaried = replace(wf, ft_salaried=True)
    contracted = wf.n_ft * policy.ft_shifts_per_week * 8
    agents = pd.read_csv(RAW_DIR / "agents.csv")
    salaries = agents["monthly_base_rm"].sum() * 1.15 * 12 / 52        # straight from the monthly salaries
    assert optimisation.labour_cost(0, 0, policy, salaried) == pytest.approx(salaries)
    assert optimisation.labour_cost(contracted + 10, 0, policy, salaried) == pytest.approx(
        salaries + 10 * wf.pt_rate)
    sol = optimisation.solve_week(req[["date", "hour", "req_rostered"]], shifts, policy, salaried)
    assert sol["cost_rm"] >= salaries
    assert sol["ft_shifts"] <= wf.n_ft * policy.ft_shifts_per_week


@pytest.mark.parametrize("salaried", [False, True])
def test_weekend_and_evening_availability(solved, salaried):
    req, _, shifts, policy, wf = solved
    agents = pd.read_csv(RAW_DIR / "agents.csv")
    sol = optimisation.solve_week(req[["date", "hour", "req_rostered"]], shifts, policy, replace(wf, ft_salaried=salaried))
    s = sol["shifts"].merge(shifts[["shift_id", "contract", "end_hour"]], on="shift_id")
    s["weekend"] = pd.to_datetime(s["date"]).dt.day_of_week >= 5
    for kind, g in agents.groupby("contract"):
        mine = s[s["contract"] == kind]
        weekend = mine[mine["weekend"]].groupby("date")["agents"].sum()
        evening = mine[~mine["weekend"] & (mine["end_hour"] > 19)].groupby("date")["agents"].sum()
        assert weekend.max() <= g["weekend_available"].sum()
        assert evening.max() <= g["evening_available"].sum()
