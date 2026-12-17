"""End-to-end pipeline: retrieve -> clean -> SQLite -> forecast -> Erlang C -> IP roster -> evaluate.

Run from the project root:

    python -m src.pipeline              # full run (live DOSM API, CSV fallback)
    python -m src.pipeline --offline    # skip the API, use the committed CSVs
    python -m src.pipeline --quick      # only 6 test weeks, for a fast smoke test
"""
from __future__ import annotations

import argparse
import logging
import time
from dataclasses import replace

import pandas as pd

from . import cleaning, data_retrieval, database, forecasting, optimisation
from .config import DB_PATH, TEST_START, Policy, load_policy

log = logging.getLogger("pipeline")
FRONTIER_TARGETS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
BUFFERS = [0.0, 0.03, 0.04, 0.05, 0.10]
RECOMMENDED_BUFFER = 0.05


def _step(msg: str) -> float:
    log.info(msg)
    return time.perf_counter()


def _totals(weekly: pd.DataFrame, hourly: pd.DataFrame) -> dict:
    """Totals of one roster over all weeks."""
    return {"weeks": len(weekly), "cost_rm": weekly["cost_rm"].sum(),
            "hours_meeting_sl_pct": hourly["meets_sl"].mean() * 100, "abandoned": weekly["abandoned"].sum(),
            "abandon_cost_rm": weekly["abandon_cost_rm"].sum(),
            "ft_shifts_per_week": weekly["ft_shifts"].mean(), "pt_shifts_per_week": weekly["pt_shifts"].mean()}


def pay_model_scenarios(clean: pd.DataFrame, calls: pd.Series, aht: pd.Series, weeks: list[str],
                        shifts: pd.DataFrame, policy: Policy, wf: optimisation.Workforce,
                        hourly_paid: list[dict]) -> pd.DataFrame:
    """Compare the rosters when full-timers are paid per rostered hour or a fixed salary.

    ``hourly_paid`` holds the totals already computed for the hours-rostered case. For fixed
    salaries every roster is optimised again, because full-time hours are then free at the margin.
    The legacy roster needs more full-time hours than the contracts contain. Those extra hours are
    priced at the part-time rate, the cheapest way to cover them.
    """
    rows = [{"pay_model": "hours_rostered", **r} for r in hourly_paid]
    salaried = replace(wf, ft_salaried=True)
    r = optimisation.run_scenarios(clean, calls, aht, weeks, shifts, policy, salaried, include=("legacy",))
    rows.append({"pay_model": "fixed_salary", "roster": "legacy", **_totals(r["weekly"], r["hourly"])})
    for b in BUFFERS:
        r = optimisation.run_scenarios(clean, calls, aht, weeks, shifts, policy, salaried,
                                       buffer=b, include=("forecast",))
        rows.append({"pay_model": "fixed_salary", "roster": f"buffer_{b:.0%}", **_totals(r["weekly"], r["hourly"])})
    return pd.DataFrame(rows)


def wage_scenarios(hours: dict[str, tuple[float, float]], n_weeks: int, wf: optimisation.Workforce,
                   dosm_hourly: float, growth: dict) -> pd.DataFrame:
    """Re-price the rosters with wages from the DOSM API: the clerical median, then a year of growth.

    ``hours`` maps a roster name to its (full-time, part-time) paid hours over all weeks. Growth
    scales both rates alike, so it changes the bill and not the best shift plan.
    """
    cases = [("agent_file", wf.ft_rate, 0.0), ("dosm_median", dosm_hourly, 0.0),
             ("dosm_average_growth", dosm_hourly, growth["average"]),
             ("dosm_latest_growth", dosm_hourly, growth["latest"])]
    rows = []
    for name, ft_rate, g in cases:
        ft, pt = ft_rate * (1 + g), wf.pt_rate * (1 + g)
        for roster, (ft_hours, pt_hours) in hours.items():
            rows.append({"scenario": name, "roster": roster, "ft_rate": ft, "pt_rate": pt, "wage_growth": g,
                         "weeks": n_weeks, "cost_rm": ft_hours * ft + pt_hours * pt})
    return pd.DataFrame(rows)


def run(use_api: bool = True, quick: bool = False) -> None:
    """Run every stage and store all outputs in ``db/roster.db``."""
    t_all = time.perf_counter()
    policy = load_policy()
    database.reset_database()

    # 1. retrieval -------------------------------------------------------------------
    _step("1/6 retrieving data (DOSM API: %s)" % ("on" if use_api else "off"))
    tables, sources = data_retrieval.retrieve_all(use_api)
    for r in sources.itertuples():
        log.info("    %-18s %-4s %6d rows", r.table, r.source, r.rows)

    # 2. cleaning --------------------------------------------------------------------
    _step("2/6 cleaning hourly data")
    clean, dq_log, fixes = cleaning.clean_hourly(tables["raw_hourly"])
    for r in dq_log.itertuples():
        log.info("    %-52s %4d  -> %s", r.check, r.issues_found, r.action)

    agents = tables["agents"]
    wf = optimisation.Workforce.from_agents(agents)
    dosm_cost = data_retrieval.clerical_wage_cost(tables["dosm_wages"])
    growth = data_retrieval.clerical_wage_growth(tables["dosm_wages"])
    log.info("    FT rate RM%.2f/h (DOSM %d clerical median RM%.0f -> RM%.2f/h loaded), PT rate RM%.2f/h",
             wf.ft_rate, dosm_cost["year"], dosm_cost["median_monthly_rm"], dosm_cost["loaded_hourly_rm"], wf.pt_rate)

    # 3. store inputs ------------------------------------------------------------------
    _step("3/6 writing inputs to SQLite (%s)" % DB_PATH)
    holidays = tables["holidays"]
    shifts = tables["shift_templates"]
    with database.connect() as conn:
        database.write_table(conn, "data_sources", sources.rename(columns={"table": "table_name"}))
        database.write_table(conn, "raw_hourly", tables["raw_hourly"])
        database.write_table(conn, "clean_hourly", clean)
        database.write_table(conn, "holidays", holidays)
        database.write_table(conn, "agents", agents)
        database.write_table(conn, "shift_templates", shifts)
        database.write_table(conn, "cost_parameters", tables["cost_parameters"])
        database.write_table(conn, "dosm_wages", tables["dosm_wages"])
        database.write_table(conn, "dosm_labour_force", tables["dosm_labour_force"])
        database.write_table(conn, "data_quality_log", dq_log)
        database.write_table(conn, "data_quality_fixes", fixes)
        database.write_table(conn, "workforce", pd.DataFrame([{
            "n_ft": wf.n_ft, "n_pt": wf.n_pt, "ft_rate": wf.ft_rate, "pt_rate": wf.pt_rate,
            "ft_weekly_salary": wf.ft_weekly_salary,
            "dosm_year": dosm_cost["year"], "dosm_clerical_median_rm": dosm_cost["median_monthly_rm"],
            "dosm_loaded_hourly_rm": dosm_cost["loaded_hourly_rm"],
            "dosm_growth_latest": growth["latest"], "dosm_growth_average": growth["average"]}]))

    # the rest of the pipeline reads the clean data back from SQLite
    clean = database.read_table("clean_hourly")
    clean["datetime"] = pd.to_datetime(clean["datetime"])

    # 4. forecasting ---------------------------------------------------------------------
    _step("4/6 forecasting (choose on Oct-Dec 2025, refit on 2025, test on 2026)")
    fc = forecasting.run_forecasts(clean)
    overall = fc["metrics"][fc["metrics"]["scope"] == "overall"]
    for r in fc["metrics"][fc["metrics"]["scope"] == "validation"].itertuples():
        log.info("    validation %-15s MAPE %5.2f%%", r.model, r.mape)
    for r in overall.itertuples():
        log.info("    test       %-15s MAE %6.2f  RMSE %6.2f  MAPE %5.2f%%  bias %+5.2f", r.model, r.mae, r.rmse, r.mape, r.bias)
    best = fc["best_model"]["model"].iloc[0]
    log.info("    model used for rostering: %s", best)

    # planning inputs aligned with clean's index
    key = clean["datetime"].dt.strftime("%Y-%m-%d %H:%M")
    fmap = fc["forecasts"][fc["forecasts"]["model"] == best].set_index("datetime")["forecast_calls"]
    forecast_calls = key.map(fmap).astype(float)
    aht_forecast = clean["hour"].map(fc["aht_profile"].set_index("hour")["aht_forecast_sec"])

    # Erlang C requirement table (forecast basis and actual basis) for the test period
    test = clean[clean["date"] >= TEST_START].copy()
    test["fc_calls"] = forecast_calls.loc[test.index]
    test["fc_aht"] = aht_forecast.loc[test.index]
    req_fc = optimisation.add_requirement(test, "fc_calls", "fc_aht", policy)
    req_act = optimisation.add_requirement(test, "calls_offered", "avg_handle_time_sec", policy)
    req = pd.concat([
        req_fc.assign(basis="forecast", calls=req_fc["fc_calls"], aht_sec=req_fc["fc_aht"]),
        req_act.assign(basis="actual", calls=req_act["calls_offered"], aht_sec=req_act["avg_handle_time_sec"]),
    ])
    req["datetime"] = req["datetime"].dt.strftime("%Y-%m-%d %H:%M")

    with database.connect() as conn:
        database.write_table(conn, "forecasts", fc["forecasts"])
        database.write_table(conn, "forecast_metrics", fc["metrics"])
        database.write_table(conn, "demand_effects", fc["effects"])
        database.write_table(conn, "aht_profile", fc["aht_profile"])
        database.write_table(conn, "model_choice", fc["best_model"])
        database.write_table(conn, "requirements", req)

    # 5. optimisation ------------------------------------------------------------------
    weeks = optimisation.test_weeks(clean["date"], TEST_START, clean["date"].max())
    if quick:
        weeks = weeks[::7]
    t = _step(f"5/6 optimising {len(weeks)} test weeks ({weeks[0]} .. {weeks[-1]})")
    res = optimisation.run_scenarios(clean, forecast_calls, aht_forecast, weeks, shifts, policy, wf)
    log.info("    done in %.1fs, statuses %s", time.perf_counter() - t,
             res["weekly"].groupby("scenario")["status"].value_counts().to_dict())
    tot = res["weekly"].groupby("scenario").agg(cost=("cost_rm", "sum"), sl=("hours_meeting_sl_pct", "mean"),
                                                 aband=("abandoned", "sum"))
    for scen, r in tot.iterrows():
        log.info("    %-18s cost RM%10s  hours meeting SL %5.1f%%  abandoned %8.0f",
                 scen, f"{r.cost:,.0f}", r.sl, r.aband)

    with database.connect() as conn:
        database.write_table(conn, "roster_weekly", res["weekly"])
        database.write_table(conn, "roster_hourly", res["hourly"])
        database.write_table(conn, "roster_shifts", res["shifts"])

    # 6. what-if sweeps: service-level target frontier and forecast safety buffer ----------
    t = _step("6/6 what-if sweeps (SL target, forecast buffer, pay model, DOSM wages)")
    frontier = []
    for target in FRONTIER_TARGETS:
        p = policy.with_changes(sl_target=target)
        r = optimisation.run_scenarios(clean, forecast_calls, aht_forecast, weeks, shifts, p, wf,
                                       include=("forecast",))
        h = r["hourly"]
        sl80 = (h["service_level"] >= policy.sl_target - 1e-9).mean() * 100
        frontier.append({"sl_target": target, "weeks": len(weeks), "cost_rm": r["weekly"]["cost_rm"].sum(),
                         "hours_meeting_target_pct": h["meets_sl"].mean() * 100,
                         "hours_meeting_80_pct": sl80, "abandoned": h["abandoned"].sum()})
        log.info("    target %.2f  cost RM%s  meets own target %.1f%%", target,
                 f"{frontier[-1]['cost_rm']:,.0f}", frontier[-1]["hours_meeting_target_pct"])
    legacy = res["weekly"][res["weekly"]["scenario"] == "legacy"]
    legacy_hourly = res["hourly"][res["hourly"]["scenario"] == "legacy"]
    hourly_paid = [{"roster": "legacy", **_totals(legacy, legacy_hourly)}]
    paid_hours = {"legacy": (legacy["paid_hours"].sum(), 0.0)}
    buffers = []
    for b in BUFFERS:
        r = optimisation.run_scenarios(clean, forecast_calls, aht_forecast, weeks, shifts, policy, wf,
                                       buffer=b, include=("forecast",))
        buffers.append({"forecast_buffer": b, "weeks": len(weeks), "cost_rm": r["weekly"]["cost_rm"].sum(),
                        "hours_meeting_sl_pct": r["hourly"]["meets_sl"].mean() * 100,
                        "abandoned": r["hourly"]["abandoned"].sum()})
        hourly_paid.append({"roster": f"buffer_{b:.0%}", **_totals(r["weekly"], r["hourly"])})
        if b == RECOMMENDED_BUFFER:
            pt_hours = (r["weekly"]["paid_hours"] * r["weekly"]["pt_hours_share"]).sum()
            paid_hours["recommended"] = (r["weekly"]["paid_hours"].sum() - pt_hours, pt_hours)
        log.info("    buffer %3.0f%%  cost RM%s  hours meeting SL %.1f%%", b * 100,
                 f"{buffers[-1]['cost_rm']:,.0f}", buffers[-1]["hours_meeting_sl_pct"])
    with database.connect() as conn:
        database.write_table(conn, "whatif_frontier", pd.DataFrame(frontier))
        database.write_table(conn, "buffer_sensitivity", pd.DataFrame(buffers))

    pay = pay_model_scenarios(clean, forecast_calls, aht_forecast, weeks, shifts, policy, wf,
                              hourly_paid)
    for r in pay.itertuples():
        log.info("    %-14s %-25s cost RM%s  hours meeting SL %.1f%%  abandoned %s", r.pay_model, r.roster,
                 f"{r.cost_rm:,.0f}", r.hours_meeting_sl_pct, f"{r.abandoned:,.0f}")
    wages = wage_scenarios(paid_hours, len(weeks), wf, dosm_cost["loaded_hourly_rm"], growth)
    for r in wages.itertuples():
        log.info("    wages %-20s %-12s FT RM%.2f/h  cost RM%s", r.scenario, r.roster, r.ft_rate, f"{r.cost_rm:,.0f}")
    with database.connect() as conn:
        database.write_table(conn, "pay_model_scenarios", pay)
        database.write_table(conn, "wage_scenarios", wages)
    log.info("    done in %.1fs", time.perf_counter() - t)
    log.info("pipeline finished in %.1fs -> %s", time.perf_counter() - t_all, DB_PATH)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="do not call the DOSM API")
    parser.add_argument("--quick", action="store_true", help="optimise only every 7th test week")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    run(use_api=not args.offline, quick=args.quick)


if __name__ == "__main__":
    main()
