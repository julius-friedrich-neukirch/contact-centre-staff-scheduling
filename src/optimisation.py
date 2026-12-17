"""Model 3: weekly roster by integer programming (PuLP + CBC), and its evaluation.

For one week (7 days x 14 open hours):

    decision    x[d, s] >= 0 integer   agents working shift template s on day d
                u[d, h] >= 0           uncovered agent-hours (shortfall), penalised
    minimise    sum_{d,s} c_s * x[d, s]  +  P * sum_{d,h} u[d, h]
    subject to  sum_{s covers h} x[d, s] + u[d, h] >= R[d, h]      every open hour
                sum_{s in FT} x[d, s] <= N_FT,  sum_{s in PT} x[d, s] <= N_PT    every day
                sum_{d, s in FT} x[d, s] <= N_FT * 5                (FT contract shifts/week)
                sum_{d, s in PT} x[d, s] <= N_PT * 6                (PT contract shifts/week)
                agents per day <= agents available at weekends / in the evening    (agents.csv)
                PT paid hours <= 30% of all paid hours              (company policy)

c_s = paid hours x average loaded hourly rate of the contract type, R = rostered requirement
from Erlang C, P = RM500 per agent-hour. A shift "covers" an hour if the hour is inside the
shift and is not its unpaid break hour.

Full-time pay can be costed in two ways (``Workforce.ft_salaried``):

    hours rostered   full-timers are paid for the shifts they are given (the base case)
    fixed salary     the monthly salaries are paid whatever the roster looks like, so only
                     part-time hours can still change the labour cost

The roster is planned on a requirement (from forecast or actual calls) and always *scored*
on the actual calls of that week.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pulp

from . import erlang
from .config import EVENING_AFTER, FT_SHIFT_HOURS, ON_COST_FACTOR, OPEN_HOURS, SHORTFALL_PENALTY_RM, Policy

TIE_BREAK_RM_PER_HOUR = 0.01     # salaried full-timers: avoids rostering people for nothing


@dataclass
class Workforce:
    """Headcount, pay and availability per contract type.

    ``ft_salaried`` switches full-time pay from hours rostered to the fixed monthly salaries.
    Hours beyond the full-time contract (only the legacy roster needs them) are then priced at the
    part-time rate, the cheapest way to cover them.
    ``available`` holds the share of agents per contract that can work weekends, evenings or both.
    """

    n_ft: int
    n_pt: int
    ft_rate: float
    pt_rate: float
    ft_weekly_salary: float = 0.0            # salary incl. on-costs of one full-timer per week
    ft_salaried: bool = False
    available: dict[tuple[str, str], float] = field(default_factory=dict)

    @classmethod
    def from_agents(cls, agents: pd.DataFrame) -> "Workforce":
        ft = agents[agents["contract"] == "full_time"]
        pt = agents[agents["contract"] == "part_time"]
        available = {}
        for contract, g in (("full_time", ft), ("part_time", pt)):
            weekend, evening = g["weekend_available"] == 1, g["evening_available"] == 1
            available[contract, "weekend"] = float(weekend.mean())
            available[contract, "evening"] = float(evening.mean())
            available[contract, "both"] = float((weekend & evening).mean())
        return cls(len(ft), len(pt), float(ft["loaded_hourly_cost_rm"].mean()),
                   float(pt["loaded_hourly_cost_rm"].mean()),
                   float(ft["monthly_base_rm"].mean() * ON_COST_FACTOR * 12 / 52), available=available)

    def cap(self, contract: str, when: str) -> int:
        """Agents of a contract type available at weekends, in the evening or both."""
        n = self.n_ft if contract == "full_time" else self.n_pt
        return round(n * self.available.get((contract, when), 1.0))


def labour_cost(ft_hours: float, pt_hours: float, policy: Policy, wf: Workforce) -> float:
    """Weekly labour cost in RM of the given paid hours under the workforce's pay model."""
    if not wf.ft_salaried:
        return ft_hours * wf.ft_rate + pt_hours * wf.pt_rate
    extra = max(0.0, ft_hours - wf.n_ft * policy.ft_shifts_per_week * FT_SHIFT_HOURS)
    return wf.n_ft * wf.ft_weekly_salary + (extra + pt_hours) * wf.pt_rate


def coverage_matrix(shifts: pd.DataFrame) -> pd.DataFrame:
    """1 if shift template (row) puts an agent on the phones in open hour (column)."""
    mat = {}
    for s in shifts.itertuples():
        brk = s.unpaid_break_hour
        mat[s.shift_id] = [int(s.start_hour <= h < s.end_hour and not (pd.notna(brk) and h == brk))
                           for h in OPEN_HOURS]
    return pd.DataFrame(mat, index=OPEN_HOURS).T


def week_dates(week_start: str) -> list[str]:
    """The seven dates (Mon-Sun) of a week."""
    return list(pd.date_range(week_start, periods=7).strftime("%Y-%m-%d"))


def test_weeks(dates: pd.Series, start: str, end: str) -> list[str]:
    """Monday week-starts whose whole week lies inside [start, end]."""
    first = pd.Timestamp(start)
    first += pd.Timedelta(days=(7 - first.dayofweek) % 7)
    last_full = pd.Timestamp(end) - pd.Timedelta(days=6)
    available = set(dates)
    return [d.strftime("%Y-%m-%d") for d in pd.date_range(first, last_full, freq="W-MON")
            if all(x in available for x in week_dates(d.strftime("%Y-%m-%d")))]


def add_requirement(df: pd.DataFrame, calls_col: str, aht_col: str, policy: Policy) -> pd.DataFrame:
    """Add Erlang C ``req_productive`` and shrinkage-adjusted ``req_rostered`` columns."""
    out = df.copy()
    out["req_productive"] = [
        erlang.required_agents(c, a, policy.sl_target, policy.sl_threshold_sec)
        for c, a in zip(out[calls_col], out[aht_col])
    ]
    out["req_rostered"] = [erlang.rostered_requirement(r, policy.shrinkage) for r in out["req_productive"]]
    return out


def solve_week(req: pd.DataFrame, shifts: pd.DataFrame, policy: Policy, wf: Workforce,
               time_limit: int = 20) -> dict:
    """Solve the weekly roster IP for one week's hourly requirement.

    Args:
        req: rows for one week with columns ``date``, ``hour``, ``req_rostered``.
    Returns:
        dict with ``status``, ``shifts`` (date, shift_id, agents), ``coverage`` (date, hour,
        rostered), ``cost_rm``, ``paid_hours``, ``ft_shifts``, ``pt_shifts``,
        ``pt_hours_share``, ``shortfall_agent_hours`` and ``solve_sec``.
    """
    cover = coverage_matrix(shifts)
    days = sorted(req["date"].unique())
    sid = list(shifts["shift_id"])
    contract = dict(zip(shifts["shift_id"], shifts["contract"]))
    hours = dict(zip(shifts["shift_id"], shifts["paid_hours"]))
    ends = dict(zip(shifts["shift_id"], shifts["end_hour"]))
    ft_rate = TIE_BREAK_RM_PER_HOUR if wf.ft_salaried else wf.ft_rate      # a salary is already paid
    rate = {s: hours[s] * (ft_rate if contract[s] == "full_time" else wf.pt_rate) for s in sid}
    ft = [s for s in sid if contract[s] == "full_time"]
    pt = [s for s in sid if contract[s] == "part_time"]

    m = pulp.LpProblem("weekly_roster", pulp.LpMinimize)
    x = {(d, s): pulp.LpVariable(f"x_{d}_{s}", lowBound=0, cat="Integer") for d in days for s in sid}
    short = {(r.date, r.hour): pulp.LpVariable(f"short_{r.date}_{r.hour}", lowBound=0)
             for r in req.itertuples()}

    m += pulp.lpSum(x[k] * rate[k[1]] for k in x) + SHORTFALL_PENALTY_RM * pulp.lpSum(short.values())
    for r in req.itertuples():
        m += (pulp.lpSum(x[r.date, s] for s in sid if cover.at[s, r.hour])
              + short[r.date, r.hour] >= int(r.req_rostered))
    for d in days:
        weekend = pd.Timestamp(d).day_of_week >= 5
        for kind, group in (("full_time", ft), ("part_time", pt)):
            evening = [s for s in group if ends[s] > EVENING_AFTER]
            m += pulp.lpSum(x[d, s] for s in group) <= (wf.cap(kind, "weekend") if weekend else
                                                        wf.n_ft if kind == "full_time" else wf.n_pt)
            m += pulp.lpSum(x[d, s] for s in evening) <= wf.cap(kind, "both" if weekend else "evening")
    m += pulp.lpSum(x[d, s] for d in days for s in ft) <= wf.n_ft * policy.ft_shifts_per_week
    m += pulp.lpSum(x[d, s] for d in days for s in pt) <= wf.n_pt * policy.pt_shifts_per_week
    m += (pulp.lpSum(x[d, s] * hours[s] for d in days for s in pt)
          <= policy.max_pt_share * pulp.lpSum(x[k] * hours[k[1]] for k in x))

    t0 = time.perf_counter()
    m.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=time_limit, gapRel=0.01))
    solve_sec = time.perf_counter() - t0

    val = {k: int(round(v.value() or 0)) for k, v in x.items()}
    shift_rows = pd.DataFrame([{"date": d, "shift_id": s, "agents": val[d, s]} for d, s in x])
    cov = req[["date", "hour"]].copy()
    cov["rostered"] = [sum(val[r.date, s] for s in sid if cover.at[s, r.hour]) for r in req.itertuples()]
    paid = sum(val[k] * hours[k[1]] for k in x)
    pt_paid = sum(val[d, s] * hours[s] for d in days for s in pt)
    return {
        "status": pulp.LpStatus[m.status],
        "shifts": shift_rows,
        "coverage": cov,
        "cost_rm": float(labour_cost(paid - pt_paid, pt_paid, policy, wf)),
        "paid_hours": float(paid),
        "ft_shifts": int(sum(val[d, s] for d in days for s in ft)),
        "pt_shifts": int(sum(val[d, s] for d in days for s in pt)),
        "pt_hours_share": float(pt_paid / paid) if paid else 0.0,
        "shortfall_agent_hours": float(sum(v.value() or 0 for v in short.values())),
        "solve_sec": solve_sec,
    }


def score_on_actuals(actual: pd.DataFrame, rostered: pd.Series, policy: Policy) -> pd.DataFrame:
    """Service level and abandoned calls that a roster achieves on the *actual* calls.

    Args:
        actual: one week of clean hourly data (``calls_offered``, ``avg_handle_time_sec``).
        rostered: rostered agents per row of ``actual`` (same index).
    """
    out = actual[["datetime", "date", "hour", "calls_offered", "avg_handle_time_sec"]].copy()
    out = out.rename(columns={"calls_offered": "actual_calls", "avg_handle_time_sec": "actual_aht_sec"})
    out["rostered"] = rostered.values
    out["productive"] = [erlang.productive_from_rostered(r, policy.shrinkage) for r in out["rostered"]]
    out["service_level"] = [erlang.service_level(c, a, n, policy.sl_threshold_sec)
                            for c, a, n in zip(out["actual_calls"], out["actual_aht_sec"], out["productive"])]
    out["meets_sl"] = (out["service_level"] >= policy.sl_target - 1e-9).astype(int)
    out["abandoned"] = [erlang.abandoned_calls(c, s) for c, s in zip(out["actual_calls"], out["service_level"])]
    return out


def legacy_week(actual: pd.DataFrame, policy: Policy, wf: Workforce) -> tuple[pd.DataFrame, dict]:
    """Score the current flat roster: productive agents as logged, all full-time."""
    out = actual[["datetime", "date", "hour", "calls_offered", "avg_handle_time_sec", "agents_on_floor"]].copy()
    out = out.rename(columns={"calls_offered": "actual_calls", "avg_handle_time_sec": "actual_aht_sec",
                              "agents_on_floor": "productive"})
    out["rostered"] = out["productive"] / (1 - policy.shrinkage)
    out["service_level"] = [erlang.service_level(c, a, n, policy.sl_threshold_sec)
                            for c, a, n in zip(out["actual_calls"], out["actual_aht_sec"], out["productive"])]
    out["meets_sl"] = (out["service_level"] >= policy.sl_target - 1e-9).astype(int)
    out["abandoned"] = [erlang.abandoned_calls(c, s) for c, s in zip(out["actual_calls"], out["service_level"])]
    paid = float(out["rostered"].sum())
    summary = {"status": "Legacy", "cost_rm": labour_cost(paid, 0.0, policy, wf), "paid_hours": paid,
               "ft_shifts": int(round(paid / 8)), "pt_shifts": 0, "pt_hours_share": 0.0,
               "shortfall_agent_hours": 0.0, "solve_sec": 0.0}
    return out, summary


def weekly_summary(week_start: str, scenario: str, hourly: pd.DataFrame, solve: dict, policy: Policy) -> dict:
    """One row of the ``roster_weekly`` table."""
    abandoned = float(hourly["abandoned"].sum())
    return {
        "week_start": week_start, "scenario": scenario, "status": solve["status"],
        "cost_rm": solve["cost_rm"], "paid_hours": solve["paid_hours"],
        "ft_shifts": solve["ft_shifts"], "pt_shifts": solve["pt_shifts"],
        "pt_hours_share": solve["pt_hours_share"],
        "shortfall_agent_hours": solve["shortfall_agent_hours"],
        "hours_meeting_sl_pct": float(100 * hourly["meets_sl"].mean()),
        "calls": int(hourly["actual_calls"].sum()), "abandoned": abandoned,
        "abandon_cost_rm": abandoned * policy.abandon_cost_rm, "solve_sec": solve["solve_sec"],
    }


def plan_and_score_week(week_start: str, clean: pd.DataFrame, plan_calls: pd.Series, plan_aht: pd.Series,
                        shifts: pd.DataFrame, policy: Policy, wf: Workforce,
                        buffer: float = 0.0) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Build a roster from planning inputs and score it on the actual calls of the week.

    Args:
        clean: clean hourly data (actuals) - any range containing the week.
        plan_calls, plan_aht: planning calls/AHT aligned with ``clean``'s index (forecast or actual).
        buffer: extra share added to planned calls (e.g. 0.05 = plan for 5% more calls).
    Returns:
        (weekly summary dict, hourly scored frame with planned requirement, shift counts frame)
    """
    wk = clean[clean["date"].isin(week_dates(week_start))].copy()
    wk["plan_calls"] = plan_calls.loc[wk.index] * (1 + buffer)
    wk["plan_aht"] = plan_aht.loc[wk.index]
    wk = add_requirement(wk, "plan_calls", "plan_aht", policy)
    sol = solve_week(wk[["date", "hour", "req_rostered"]], shifts, policy, wf)
    rostered = wk[["date", "hour"]].merge(sol["coverage"], on=["date", "hour"], how="left")["rostered"]
    rostered.index = wk.index
    hourly = score_on_actuals(wk, rostered, policy)
    hourly["planned_requirement"] = wk["req_rostered"].values
    return weekly_summary(week_start, "", hourly, sol, policy), hourly, sol["shifts"]


def run_scenarios(clean: pd.DataFrame, forecast_calls: pd.Series, aht_forecast: pd.Series,
                  weeks: list[str], shifts: pd.DataFrame, policy: Policy, wf: Workforce,
                  buffer: float = 0.0, include: tuple[str, ...] = ("forecast", "perfect_foresight", "legacy"),
                  ) -> dict[str, pd.DataFrame]:
    """Run the forecast-based, perfect-foresight and legacy rosters for every week.

    ``forecast_calls`` / ``aht_forecast`` must be aligned with ``clean``'s index (NaN outside
    the test period is fine).
    """
    weekly, hourly_all, shifts_all = [], [], []
    for wk in weeks:
        for scen in include:
            if scen == "legacy":
                actual = clean[clean["date"].isin(week_dates(wk))]
                hourly, summ = legacy_week(actual, policy, wf)
                hourly["planned_requirement"] = np.nan
                summ = weekly_summary(wk, scen, hourly, summ, policy)
                sh = None
            else:
                calls = forecast_calls if scen == "forecast" else clean["calls_offered"].astype(float)
                aht = aht_forecast if scen == "forecast" else clean["avg_handle_time_sec"]
                b = buffer if scen == "forecast" else 0.0
                summ, hourly, sh = plan_and_score_week(wk, clean, calls, aht, shifts, policy, wf, b)
                summ["scenario"] = scen
            weekly.append(summ)
            hourly_all.append(hourly.assign(week_start=wk, scenario=scen))
            if sh is not None:
                shifts_all.append(sh.assign(week_start=wk, scenario=scen))
    hourly_df = pd.concat(hourly_all, ignore_index=True)
    hourly_df["datetime"] = pd.to_datetime(hourly_df["datetime"]).dt.strftime("%Y-%m-%d %H:%M")
    return {
        "weekly": pd.DataFrame(weekly),
        "hourly": hourly_df,
        "shifts": pd.concat(shifts_all, ignore_index=True) if shifts_all else pd.DataFrame(),
    }
