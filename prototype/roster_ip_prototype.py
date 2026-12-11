"""
VALIDATED PROTOTYPE of the core model chain. This is a proof that the approach works on this data,
not the final code: Claude Code should refactor it into src/ modules.

Chain:  hourly calls + AHT  -> Erlang C required productive agents (80/20 target)
        -> rostered agents = ceil(required / (1 - shrinkage))
        -> integer program (PuLP/CBC): choose how many of each shift to run per day at minimum cost
        -> compare against the legacy flat roster on cost and service level

This prototype uses ACTUAL calls (perfect foresight) to measure the best achievable roster.
The final project must use FORECAST calls (train 2025, test 2026) and then evaluate on actuals.

Run from the project root:  python prototype/roster_ip_prototype.py            (3 sample weeks)
                            python prototype/roster_ip_prototype.py --all      (all 94 weeks, ~2-3 min)
Requires PuLP 2.x (PuLP 4 changed the LpVariable API).
"""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pulp

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
SL_TARGET, SL_SEC = 0.80, 20


def erlang_c_service_level(calls, aht, agents, t=SL_SEC, interval=3600):
    if calls <= 0:
        return 1.0
    a = calls * aht / interval
    n = int(agents)
    if n <= a:
        return 0.0
    s, term = 0.0, 1.0
    for k in range(n):
        if k > 0:
            term *= a / k
        s += term
    term_n = term * a / n
    pw = term_n * (n / (n - a)) / (s + term_n * (n / (n - a)))
    return 1 - pw * math.exp(-(n - a) * t / aht)


def required_agents(calls, aht, target=SL_TARGET):
    n = max(1, math.ceil(calls * aht / 3600))
    while erlang_c_service_level(calls, aht, n) < target:
        n += 1
    return n


def clean(df):
    df = df.drop_duplicates()
    df = df.dropna(subset=["calls_offered"])          # final project: impute instead (e.g. same hour, previous week)
    df = df[df.avg_handle_time_sec < 1000].copy()     # final project: fix unit (divide by 60) instead of dropping
    return df


def covers(shift, hour):
    in_shift = shift.start_hour <= hour < shift.end_hour
    on_break = pd.notna(shift.unpaid_break_hour) and hour == shift.unpaid_break_hour
    return in_shift and not on_break


def solve_week(w, shifts, params, n_ft, n_pt, ft_rate, pt_rate, short_penalty=500.0):
    shrink = params["shrinkage_rate"]
    days = sorted(w.date.unique())
    w = w.copy()
    w["req_productive"] = [required_agents(c, a) for c, a in zip(w.calls_offered, w.avg_handle_time_sec)]
    w["req_rostered"] = np.ceil(w.req_productive / (1 - shrink)).astype(int)

    m = pulp.LpProblem("weekly_roster", pulp.LpMinimize)
    x = {(d, s.shift_id): pulp.LpVariable(f"x_{d}_{s.shift_id}", lowBound=0, cat="Integer")
         for d in days for s in shifts.itertuples()}
    short = {(r.date, r.hour): pulp.LpVariable(f"short_{r.date}_{r.hour}", lowBound=0)
             for r in w.itertuples()}
    rate = {s.shift_id: s.paid_hours * (ft_rate if s.contract == "full_time" else pt_rate) for s in shifts.itertuples()}
    ft = [s.shift_id for s in shifts.itertuples() if s.contract == "full_time"]
    pt = [s.shift_id for s in shifts.itertuples() if s.contract == "part_time"]
    hours = {s.shift_id: s.paid_hours for s in shifts.itertuples()}

    # objective: wage cost + heavy penalty for any unavoidable understaffing (soft constraint keeps every week feasible)
    m += pulp.lpSum(x[k] * rate[k[1]] for k in x) + short_penalty * pulp.lpSum(short.values())
    for r in w.itertuples():   # coverage in every open hour
        m += pulp.lpSum(x[r.date, s.shift_id] for s in shifts.itertuples() if covers(s, r.hour)) + short[r.date, r.hour] >= r.req_rostered
    for d in days:             # daily headcount
        m += pulp.lpSum(x[d, s] for s in ft) <= n_ft
        m += pulp.lpSum(x[d, s] for s in pt) <= n_pt
    m += pulp.lpSum(x[d, s] for d in days for s in ft) <= n_ft * params["ft_shifts_per_week"]   # weekly contracts
    m += pulp.lpSum(x[d, s] for d in days for s in pt) <= n_pt * params["pt_shifts_per_week"]
    m += (pulp.lpSum(x[d, s] * hours[s] for d in days for s in pt)                               # part-time policy
          <= params["max_part_time_share"] * pulp.lpSum(x[k] * hours[k[1]] for k in x))
    # time limit + 1% optimality gap: a few weeks are otherwise slow to prove optimal
    m.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=20, gapRel=0.01))

    w["rostered_opt"] = [sum(x[r.date, s.shift_id].value() for s in shifts.itertuples() if covers(s, r.hour)) for r in w.itertuples()]
    w["productive_opt"] = np.floor(w.rostered_opt * (1 - shrink) + 1e-6).astype(int)
    w["sl_opt"] = [erlang_c_service_level(c, a, n) for c, a, n in zip(w.calls_offered, w.avg_handle_time_sec, w.productive_opt)]
    opt_cost = sum(x[k].value() * rate[k[1]] for k in x)
    legacy_cost = (w.agents_on_floor / (1 - shrink)).sum() * ft_rate   # legacy roster is all full-time
    return {
        "week": days[0], "status": pulp.LpStatus[m.status],
        "opt_cost_rm": round(opt_cost), "legacy_cost_rm": round(legacy_cost),
        "saving_pct": round(100 * (1 - opt_cost / legacy_cost), 1),
        "legacy_hours_meeting_sl_pct": round(100 * (w.service_level_20s >= SL_TARGET).mean(), 1),
        "opt_hours_meeting_sl_pct": round(100 * (w.sl_opt >= SL_TARGET).mean(), 1),
        "ft_shifts": int(sum(x[d, s].value() for d in days for s in ft)),
        "pt_shifts": int(sum(x[d, s].value() for d in days for s in pt)),
        "shortfall_agent_hours": round(sum(v.value() for v in short.values()), 1),
    }


def main():
    calls = clean(pd.read_csv(RAW / "contact_centre_hourly_raw.csv"))
    agents = pd.read_csv(RAW / "agents.csv")
    shifts = pd.read_csv(RAW / "shift_templates.csv")
    params = dict(zip(*pd.read_csv(RAW / "cost_parameters.csv")[["parameter", "value"]].values.T))
    n_ft, n_pt = (agents.contract == "full_time").sum(), (agents.contract == "part_time").sum()
    ft_rate = agents.loc[agents.contract == "full_time", "loaded_hourly_cost_rm"].mean()
    pt_rate = agents.loc[agents.contract == "part_time", "loaded_hourly_cost_rm"].mean()

    if "--all" in sys.argv:
        weeks = pd.date_range("2025-01-06", "2026-10-25", freq="W-MON")
    else:
        weeks = pd.to_datetime(["2026-03-02", "2026-06-01", "2026-10-05"])
    rows = []
    for wk in weeks:
        days = pd.date_range(wk, periods=7).strftime("%Y-%m-%d")
        rows.append(solve_week(calls[calls.date.isin(days)], shifts, params, n_ft, n_pt, ft_rate, pt_rate))
    res = pd.DataFrame(rows)
    print(res.to_string(index=False) if len(res) <= 5 else res.describe().round(1).to_string())
    print("statuses:", res.status.value_counts().to_dict())
    if "--all" in sys.argv:
        res.to_csv(Path(__file__).parent / "prototype_results_all_weeks.csv", index=False)


if __name__ == "__main__":
    main()
