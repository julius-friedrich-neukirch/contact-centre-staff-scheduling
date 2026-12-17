"""Streamlit decision-support dashboard for contact-centre staffing.

Run from the project root (after ``python -m src.pipeline``):

    streamlit run app/dashboard.py

Every page reads from ``db/roster.db``; models are not retrained on page load. Only the
What-if page solves an optimisation, and only for the one week the user picks.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import database, erlang, optimisation  # noqa: E402
from src.config import DB_PATH, FT_SHIFT_HOURS, ON_COST_FACTOR, TEST_START, load_policy  # noqa: E402

st.set_page_config(page_title="Contact-centre staffing", layout="wide")

# ---- visual system (validated reference palette, light mode) --------------------------
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SCEN_COLOR = {"forecast": SLOT[0], "legacy": SLOT[1], "perfect_foresight": SLOT[2]}
SCEN_LABEL = {"forecast": "Optimised (forecast-based)", "legacy": "Legacy flat roster",
              "perfect_foresight": "Optimised (perfect foresight)"}
MODEL_LABEL = {"poisson_glm": "Poisson regression", "holt_winters": "Holt-Winters",
               "seasonal_naive": "Seasonal naive"}
MODEL_COLOR = {"poisson_glm": SLOT[0], "holt_winters": SLOT[2], "seasonal_naive": SLOT[1]}
DIVERGING = [[0.0, "#ec4647"], [0.5, "#efefef"], [1.0, "#1b64be"]]   # red - gray - blue
DOW = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def style(fig: go.Figure, height: int = 380, **kw) -> go.Figure:
    """Shared chart styling: recessive grid, thin marks, legend on top."""
    kw.setdefault("bargap", 0.25)
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=10, r=10, t=80, b=10),
        font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", color=INK, size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0, font=dict(color=INK_2)),
        hoverlabel=dict(bgcolor="white", font_color=INK), **kw)
    fig.update_layout(title_x=0.01, title_xanchor="left", title_xref="container", title_y=0.985, title_yanchor="top")
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, tickfont=dict(color=INK_2), title_font=dict(color=INK_2))
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, tickfont=dict(color=INK_2), title_font=dict(color=INK_2),
                     zerolinecolor=AXIS)
    return fig


def day_ticks(fig: go.Figure, datetimes: pd.Series, labels: pd.Series) -> None:
    """On an hourly categorical axis, put one tick at 08:00 of each day."""
    dt = pd.to_datetime(datetimes)
    first = dt.dt.hour == 8
    fig.update_xaxes(tickvals=list(labels[first]), ticktext=[d.strftime("%a %d %b") for d in dt[first]])


def show(fig: go.Figure, data: pd.DataFrame | None = None, label: str = "Show data table") -> None:
    """Render a chart and, below it, its table-view twin."""
    st.plotly_chart(fig, width="stretch")
    if data is not None:
        with st.expander(label):
            st.dataframe(data, width="stretch", hide_index=True)


def takeaway(text: str) -> None:
    st.info(f"**What this means for the department.** {text}")


def rm(x: float) -> str:
    return f"RM {x:,.0f}"


def delta(value: float, fmt: str) -> str | None:
    """Formatted metric delta, or None (no arrow) when there is no change."""
    return None if abs(value) < 0.5 else fmt.format(value)


# ---- data access (cached) ----------------------------------------------------------------
@st.cache_data(show_spinner=False)
def q(sql: str) -> pd.DataFrame:
    return database.read_sql(sql)


@st.cache_data(show_spinner=False)
def clean_data() -> pd.DataFrame:
    df = database.read_table("clean_hourly")
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df


@st.cache_data(show_spinner=False)
def planning_inputs() -> tuple[pd.Series, pd.Series, str]:
    """Forecast calls (chosen model) and forecast AHT, aligned with clean_data()'s index."""
    clean = clean_data()
    best = q("SELECT model FROM model_choice")["model"].iloc[0]
    fc = q(f"SELECT datetime, forecast_calls FROM forecasts WHERE model = '{best}'").set_index("datetime")
    key = clean["datetime"].dt.strftime("%Y-%m-%d %H:%M")
    calls = key.map(fc["forecast_calls"]).astype(float)
    aht = clean["hour"].map(q("SELECT * FROM aht_profile").set_index("hour")["aht_forecast_sec"])
    return calls, aht, best


if not DB_PATH.exists():
    st.error("Database not found. Run `python -m src.pipeline` from the project root first.")
    st.stop()

POLICY = load_policy()
WEEKLY = q("SELECT * FROM roster_weekly")
WEEKS = sorted(WEEKLY["week_start"].unique())
PAY = q("SELECT * FROM pay_model_scenarios").set_index(["pay_model", "roster"])
TOT = WEEKLY.groupby("scenario").agg(cost=("cost_rm", "sum"), sl=("hours_meeting_sl_pct", "mean"),
                                     abandoned=("abandoned", "sum"), aband_cost=("abandon_cost_rm", "sum"))

PAGES = ["1 · Overview: the problem", "2 · Demand forecast", "3 · Staffing requirement",
         "4 · Optimised roster", "5 · What-if analysis", "6 · Data & assumptions"]
st.sidebar.title("Contact-centre staffing")
st.sidebar.caption("Customer Service Operations & HR · Kuala Lumpur contact centre")
page = st.sidebar.radio("Page", PAGES, label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.caption(f"Evaluation period: {len(WEEKS)} weeks, {WEEKS[0]} to "
                   f"{(pd.Timestamp(WEEKS[-1]) + pd.Timedelta(days=6)).date()}. "
                   f"Service-level target {POLICY.sl_target:.0%} of calls answered in "
                   f"{POLICY.sl_threshold_sec:.0f} s.")


# =====================================================================================
# 1. Overview
# =====================================================================================
def page_overview() -> None:
    st.title("Is the current roster working?")
    st.caption("The centre rosters a flat ~30 agents on weekdays and ~18 at weekends, "
               "whatever the demand. This page shows what that costs in service and money.")
    clean = clean_data()
    legacy, fc = TOT.loc["legacy"], TOT.loc["forecast"]
    miss_share = (clean["service_level_20s"] < POLICY.sl_target).mean()

    c = st.columns(4)
    c[0].metric("Hours missing 80/20", f"{miss_share:.1%}",
                help="Legacy roster, all hours Jan 2025 - Oct 2026")
    c[1].metric("Abandoned calls", f"{legacy.abandoned:,.0f}",
                help="Legacy roster, test period. Estimate: calls x max(0, 0.9 - SL) x 0.35 (generator rule)")
    c[2].metric("Labour cost", f"RM {legacy.cost / 1e6:.2f}M", help="Legacy roster, test period")
    c[3].metric("Cost of abandoned calls", f"RM {legacy.aband_cost / 1e3:.0f}k",
                help=f"Legacy roster, test period. RM{POLICY.abandon_cost_rm:.2f} per abandoned call "
                     "(cost_parameters.csv)")
    st.caption(f"Hours missing 80/20: all open hours, Jan 2025 - Oct 2026. The other three figures: "
               f"the {len(WEEKS)} test weeks in 2026.")

    st.subheader("Where the service-level misses happen")
    clean = clean.assign(meets=(clean["service_level_20s"] >= POLICY.sl_target).astype(float))
    hm = clean.pivot_table(index="day_of_week", columns="hour", values="meets", aggfunc="mean").reindex(DOW) * 100
    fig = go.Figure(go.Heatmap(
        z=hm.values, x=[f"{h:02d}:00" for h in hm.columns], y=hm.index, zmin=60, zmax=100, zmid=80,
        colorscale=DIVERGING, xgap=2, ygap=2, colorbar=dict(title="% hours<br>meeting SL", ticksuffix="%"),
        hovertemplate="%{y} %{x}<br>%{z:.0f}% of hours meet 80/20<extra></extra>"))
    style(fig, 360, title=dict(text="Share of hours meeting the 80/20 target, legacy roster, Jan 2025 - Oct 2026",
                               font=dict(size=14)))
    fig.update_yaxes(autorange="reversed")
    show(fig, hm.round(1).reset_index().rename(columns=lambda c: f"{c:02d}:00" if isinstance(c, (int, np.integer)) else c))

    weekday = clean[(clean["is_weekend"] == 0) & (clean["is_public_holiday"] == 0)]
    wk = weekday.groupby("hour").agg(calls=("calls_offered", "mean"), legacy=("agents_on_floor", "mean"),
                                     aht=("avg_handle_time_sec", "mean"))
    wk["needed"] = [erlang.required_agents(c, a, POLICY.sl_target, POLICY.sl_threshold_sec)
                    for c, a in zip(wk["calls"], wk["aht"])]
    fig = go.Figure()
    fig.add_bar(x=[f"{h:02d}:00" for h in wk.index], y=wk["needed"], name="Agents needed on phones (Erlang C)",
                marker_color=SLOT[0], marker_line_width=0)
    fig.add_scatter(x=[f"{h:02d}:00" for h in wk.index], y=wk["legacy"], name="Agents on phones (legacy)",
                    mode="lines+markers", line=dict(color=SLOT[1], width=2), marker=dict(size=8))
    style(fig, 340, title=dict(text="Average weekday: productive agents needed vs provided", font=dict(size=14)),
          yaxis_title="productive agents")
    show(fig, wk.round(1).reset_index())

    peak = wk["needed"].idxmax()
    takeaway(
        f"The flat roster misses the service target in about **{miss_share:.0%} of open hours**. The misses "
        f"cluster in the 10:00-12:00 and 14:00-16:00 peaks and on Mondays and billing days. At "
        f"{peak:02d}:00 on an average weekday the centre needs about **{wk.loc[peak, 'needed']:.0f}** agents "
        f"on the phones but has ~{wk.loc[peak, 'legacy']:.0f}. In the evenings it has far more than it needs. "
        f"The problem is **when** the agents work, not how many there are. Over the {len(WEEKS)}-week test "
        f"period the optimised roster (page 4) cuts abandoned calls by "
        f"**{1 - fc.abandoned / legacy.abandoned:.0%}**. It also cuts labour cost by "
        f"**{1 - fc.cost / legacy.cost:.1%}**, provided full-timers are paid for the hours they are rostered.")


# =====================================================================================
# 2. Forecast
# =====================================================================================
def page_forecast() -> None:
    st.title("How many calls will we get?")
    st.caption("Three methods were compared on Oct-Dec 2025 after training on Jan-Sep 2025. They were then refitted "
               "on all of 2025 and tested on Jan-Oct 2026, one hour at a time.")
    met = q("SELECT * FROM forecast_metrics")
    best = q("SELECT model FROM model_choice")["model"].iloc[0]

    overall = met[met["scope"].isin(["overall", "daily_total"])].copy()
    tbl = overall.pivot(index="model", columns="scope", values=["mae", "rmse", "mape", "bias"])
    tbl.columns = [f"{m.upper()} ({'hourly' if s == 'overall' else 'daily total'})" for m, s in tbl.columns]
    tbl = tbl[[c for c in tbl.columns if "hourly" in c] + [c for c in tbl.columns if "daily" in c and "MAPE" in c]]
    tbl.index = [MODEL_LABEL[m] + (" (used)" if m == best else "") for m in tbl.index]
    tbl = tbl.sort_values(tbl.columns[2])
    st.subheader("Test-set accuracy (Jan-Oct 2026)")
    st.dataframe(tbl.round(2), width="stretch")
    val = met[met["scope"] == "validation"].set_index("model")["mape"].sort_values()
    st.caption("The model was chosen on the validation period, not on the test set above. Validation MAPE, Oct-Dec "
               "2025: " + ", ".join(f"{MODEL_LABEL[m]} {v:.1f}%" for m, v in val.items()) + ".")

    fcs = q("SELECT * FROM forecasts")
    fcs["datetime"] = pd.to_datetime(fcs["datetime"])
    weeks = [w for w in WEEKS]
    wk = st.select_slider("Week to inspect", options=weeks, value="2026-03-16",
                          format_func=lambda d: f"week of {pd.Timestamp(d):%d %b %Y}")
    days = optimisation.week_dates(wk)
    sel = fcs[fcs["date"].isin(days)].copy()
    sel["label"] = sel["datetime"].dt.strftime("%a %d %b %H:00")   # categorical axis: no overnight gaps
    fig = go.Figure()
    act = sel[sel["model"] == best]
    fig.add_scatter(x=act["label"], y=act["actual_calls"], name="Actual calls", mode="lines",
                    line=dict(color=INK, width=2))
    for m in ["poisson_glm", "holt_winters", "seasonal_naive"]:
        s = sel[sel["model"] == m]
        fig.add_scatter(x=s["label"], y=s["forecast_calls"], name=MODEL_LABEL[m], mode="lines",
                        line=dict(color=MODEL_COLOR[m], width=2), visible=True if m == best else "legendonly")
    style(fig, 380, title=dict(text="Hourly calls, actual vs forecast (click the legend to add models)",
                               font=dict(size=14)), yaxis_title="calls per hour", hovermode="x unified")
    day_ticks(fig, act["datetime"], act["label"])
    cal = q(f"SELECT date, MAX(holiday_name) AS holiday, MAX(is_post_holiday) AS post_holiday, "
            f"MAX(billing_window) AS billing, MAX(campaign_or_incident) AS campaign FROM clean_hourly "
            f"WHERE date BETWEEN '{days[0]}' AND '{days[-1]}' GROUP BY date")
    show(fig, sel.pivot_table(index="datetime", columns="model", values=["forecast_calls"]).round(1)
         .droplevel(0, axis=1).join(act.set_index("datetime")["actual_calls"]).reset_index())
    flags = cal[(cal["holiday"] != "") | (cal[["post_holiday", "billing", "campaign"]].sum(axis=1) > 0)]
    if len(flags):
        st.caption("Calendar events this week: " + "; ".join(
            f"{r.date}: " + ", ".join(x for x, f in [(r.holiday, r.holiday != ""), ("day after holiday", r.post_holiday),
                                                      ("billing window", r.billing), ("campaign", r.campaign)] if f)
            for r in flags.itertuples()))

    c1, c2 = st.columns(2)
    with c1:
        hr = met[met["scope"].str.startswith("hour_")].copy()
        hr["hour"] = hr["scope"].str[5:] + ":00"
        fig = go.Figure()
        for m in ["poisson_glm", "holt_winters", "seasonal_naive"]:
            s = hr[hr["model"] == m]
            fig.add_bar(x=s["hour"], y=s["mape"], name=MODEL_LABEL[m], marker_color=MODEL_COLOR[m], marker_line_width=0)
        style(fig, 360, title=dict(text="Error by hour of day (MAPE)", font=dict(size=14)),
              yaxis_title="MAPE %", barmode="group", bargroupgap=0.08)
        show(fig, hr.pivot(index="hour", columns="model", values="mape").round(2).reset_index())
    with c2:
        eff = q("SELECT * FROM demand_effects")
        eff = eff[~eff["feature"].str.contains("vs Monday|Trend")].sort_values("multiplier")
        fig = go.Figure(go.Bar(
            y=eff["feature"], x=(eff["multiplier"] - 1) * 100, orientation="h", marker_color=SLOT[0],
            marker_line_width=0, error_x=dict(type="data", symmetric=False, color=INK_2, thickness=1,
                                              array=(eff["ci_high"] - eff["multiplier"]) * 100,
                                              arrayminus=(eff["multiplier"] - eff["ci_low"]) * 100),
            hovertemplate="%{y}: %{x:+.1f}% calls<extra></extra>"))
        style(fig, 360, title=dict(text="Calendar effects on calls (regression, 95% CI)",
                                   font=dict(size=14)), xaxis_title="% change in calls vs a normal day")
        show(fig, eff.round(3))

    b = met[(met["model"] == best) & (met["scope"] == "overall")].iloc[0]
    nv = met[(met["model"] == "seasonal_naive") & (met["scope"] == "overall")].iloc[0]
    trend = q("SELECT multiplier FROM demand_effects WHERE feature LIKE 'Trend%'")["multiplier"].iloc[0]
    takeaway(
        f"The calendar regression forecasts hourly calls with an average error (MAPE) of **{b.mape:.1f}%**, against "
        f"{nv.mape:.1f}% for the simple 'same as last week' rule. It works because demand follows the calendar, "
        f"and the calendar is known in advance: public holidays cut calls by about 60%, the day after a holiday "
        f"adds ~30%, billing days 1-5 add ~20% and campaigns ~35%. Demand also grows ~{(trend - 1) * 100:.1f}% a "
        f"month. **Marketing should share its campaign calendar with workforce planning**, because campaigns are "
        f"the largest planned spike. Much of the remaining error is random (Poisson) noise that no model can "
        f"remove, so the roster needs some slack (page 5).")


# =====================================================================================
# 3. Staffing requirement
# =====================================================================================
def page_requirement() -> None:
    st.title("How many agents does that demand need?")
    st.caption("Erlang C (M/M/N queue) turns calls per hour and average handle time into the number of agents "
               "on the phones that answers 80% of calls within 20 seconds.")
    c1, c2, c3 = st.columns(3)
    calls = c1.number_input("Calls in the hour", 10, 600, 250, step=10)
    aht = c2.number_input("Average handle time (s)", 150, 600, 330, step=10)
    thr = c3.number_input("Answer threshold (s)", 5, 60, int(POLICY.sl_threshold_sec), step=5)
    need = erlang.required_agents(calls, aht, POLICY.sl_target, thr)
    curve = pd.DataFrame(erlang.service_level_curve(calls, aht, thr, max_extra=14),
                         columns=["agents", "service_level"])
    curve["service_level"] *= 100
    m = st.columns(3)
    m[0].metric("Workload (Erlangs)", f"{calls * aht / 3600:.1f}", help="calls x AHT / 3600 = agents busy on average")
    m[1].metric("Productive agents needed", need)
    m[2].metric(f"Agents to roster ({POLICY.shrinkage:.0%} shrinkage)",
                erlang.rostered_requirement(need, POLICY.shrinkage))
    fig = go.Figure()
    fig.add_scatter(x=curve["agents"], y=curve["service_level"], mode="lines+markers", name="Service level",
                    line=dict(color=SLOT[0], width=2), marker=dict(size=8),
                    hovertemplate="%{x} agents: %{y:.1f}% answered in time<extra></extra>")
    fig.add_hline(y=POLICY.sl_target * 100, line=dict(color=INK_2, width=1),
                  annotation_text=f"target {POLICY.sl_target:.0%}", annotation_font_color=INK_2)
    fig.add_vline(x=need, line=dict(color=INK_2, width=1), annotation_text=f"{need} agents",
                  annotation_font_color=INK_2)
    style(fig, 360, title=dict(text=f"Service level vs agents on the phones ({calls} calls, {aht} s AHT)",
                               font=dict(size=14)), xaxis_title="productive agents", yaxis_title="% answered within threshold",
          showlegend=False)
    fig.update_yaxes(range=[0, 101])
    show(fig, curve.round(1))

    st.subheader("Requirement for the test period, by hour")
    req = q("SELECT date, hour, basis, req_rostered FROM requirements")
    req["dow"] = pd.to_datetime(req["date"]).dt.day_name()
    dow = st.radio("Day type", DOW, horizontal=True)
    s = req[req["dow"] == dow].groupby(["hour", "basis"])["req_rostered"].mean().unstack()
    leg = q("SELECT hour, day_of_week, AVG(agents_on_floor) AS a FROM clean_hourly "
            f"WHERE date >= '{TEST_START}' GROUP BY hour, day_of_week")
    leg = leg[leg["day_of_week"] == dow].set_index("hour")["a"] / (1 - POLICY.shrinkage)
    x = [f"{h:02d}:00" for h in s.index]
    fig = go.Figure()
    fig.add_bar(x=x, y=s["forecast"], name="Required, from forecast", marker_color=SLOT[0], marker_line_width=0)
    fig.add_scatter(x=x, y=s["actual"], name="Required, from actual calls", mode="markers",
                    marker=dict(color=SLOT[2], size=9, line=dict(color="white", width=2)))
    fig.add_scatter(x=x, y=leg.values, name="Rostered under legacy", mode="lines+markers",
                    line=dict(color=SLOT[1], width=2), marker=dict(size=8))
    style(fig, 360, title=dict(text=f"Average rostered agents needed on a {dow} (incl. shrinkage)",
                               font=dict(size=14)), yaxis_title="rostered agents", hovermode="x unified")
    show(fig, pd.DataFrame({"hour": x, "required_forecast": s["forecast"].round(1).values,
                            "required_actual": s["actual"].round(1).values, "legacy": leg.round(1).values}))
    takeaway(
        "Erlang C is not linear: at the margin, one extra agent lifts the service level a lot near the target "
        "and very little above it. Staffing to the curve therefore puts agents exactly where they matter. "
        f"Because only {1 - POLICY.shrinkage:.0%} of paid time is spent on the phones (breaks, training, leave), "
        "every productive agent needed means about 1.4 agents on the roster. The legacy roster is flat across the "
        "day, while the requirement rises and falls with demand. That mismatch is what the optimiser removes.")


# =====================================================================================
# 4. Optimised roster
# =====================================================================================
def page_roster() -> None:
    st.title("The optimised weekly roster")
    st.caption("Integer programming (PuLP/CBC) chooses how many agents start each of 8 shift patterns each day, "
               "at minimum labour cost, subject to coverage, headcount, weekend and evening availability, contracts and the 30% part-time cap. "
               "The roster is planned on the **forecast** and scored on the calls that **actually** arrived.")
    leg, fc, pf = TOT.loc["legacy"], TOT.loc["forecast"], TOT.loc["perfect_foresight"]
    st.subheader(f"All {len(WEEKS)} test weeks (Jan-Oct 2026)")
    c = st.columns(4)
    c[0].metric("Labour cost, optimised", rm(fc.cost), f"{fc.cost / leg.cost - 1:+.1%} vs legacy", delta_color="inverse")
    c[1].metric("Hours meeting 80/20", f"{fc.sl:.1f}%", f"{fc.sl - leg.sl:+.1f} pp vs legacy")
    c[2].metric("Abandoned calls", f"{fc.abandoned:,.0f}", f"{fc.abandoned / leg.abandoned - 1:+.0%} vs legacy",
                delta_color="inverse")
    c[3].metric("Gap to perfect foresight", f"{fc.cost / pf.cost - 1:+.1%} cost",
                f"{fc.sl - pf.sl:+.1f} pp service", delta_color="off")

    st.subheader("Does the saving survive fixed salaries?")
    st.caption("The figures above pay full-timers for the hours they are rostered. With fixed monthly "
               "salaries (agents.csv plus 15% on-costs) the full-time bill is the same every week, so the rosters were "
               "optimised again on that basis.")
    names = {"legacy": "Legacy, extra hours at part-time rate", "buffer_0%": "Optimised, no buffer",
             "buffer_3%": "Optimised, 3% buffer", "buffer_4%": "Optimised, 4% buffer", "buffer_5%": "Optimised, 5% buffer", "buffer_10%": "Optimised, 10% buffer"}
    pay = PAY.loc["fixed_salary"].copy()
    pay["total"] = pay["cost_rm"] + pay["abandon_cost_rm"]
    st.dataframe(pd.DataFrame({
        "Roster (fixed full-time salaries)": [names[i] for i in pay.index],
        "Labour cost (RM)": pay["cost_rm"].map("{:,.0f}".format).values,
        "Hours meeting 80/20": pay["hours_meeting_sl_pct"].map("{:.1f}%".format).values,
        "Abandoned calls": pay["abandoned"].map("{:,.0f}".format).values,
        "Labour + abandoned calls (RM)": pay["total"].map("{:,.0f}".format).values}), width="stretch", hide_index=True)
    l0, b5 = pay.loc["legacy"], pay.loc["buffer_5%"]
    contract_hours = q("SELECT n_ft FROM workforce")["n_ft"].iloc[0] * POLICY.ft_shifts_per_week * FT_SHIFT_HOURS
    over = (WEEKLY.loc[WEEKLY["scenario"] == "legacy", "paid_hours"] > contract_hours).sum()
    per_call = (b5.cost_rm - l0.cost_rm) / (l0.abandoned - b5.abandoned)
    st.caption(f"With fixed salaries the 5% buffer roster costs {b5.cost_rm / l0.cost_rm - 1:+.1%} labour against the "
               f"legacy roster, and {b5.total / l0.total - 1:+.1%} once abandoned calls are "
               f"priced at RM{POLICY.abandon_cost_rm:.2f}. Each avoided abandoned call then costs RM{per_call:.2f}. "
               f"The legacy roster needs more full-time hours than the contracts contain in {over} of {len(WEEKS)} weeks.")

    w = WEEKLY.copy()
    fig = go.Figure()
    for scen in ["legacy", "forecast", "perfect_foresight"]:
        s = w[w["scenario"] == scen]
        fig.add_scatter(x=s["week_start"], y=s["cost_rm"], name=SCEN_LABEL[scen], mode="lines",
                        line=dict(color=SCEN_COLOR[scen], width=2))
    style(fig, 320, title=dict(text="Weekly labour cost", font=dict(size=14)), yaxis_title="RM per week",
          hovermode="x unified")
    c1, c2 = st.columns(2)
    with c1:
        show(fig, w.pivot(index="week_start", columns="scenario", values="cost_rm").round(0).reset_index())
    fig = go.Figure()
    for scen in ["legacy", "forecast", "perfect_foresight"]:
        s = w[w["scenario"] == scen]
        fig.add_scatter(x=s["week_start"], y=s["hours_meeting_sl_pct"], name=SCEN_LABEL[scen], mode="lines",
                        line=dict(color=SCEN_COLOR[scen], width=2))
    style(fig, 320, title=dict(text="Share of open hours meeting 80/20", font=dict(size=14)), yaxis_title="% of hours",
          hovermode="x unified")
    with c2:
        show(fig, w.pivot(index="week_start", columns="scenario", values="hours_meeting_sl_pct").round(1).reset_index())

    st.divider()
    wk = st.selectbox("Week", WEEKS, index=WEEKS.index("2026-03-02") if "2026-03-02" in WEEKS else 0,
                      format_func=lambda d: f"week of {pd.Timestamp(d):%a %d %b %Y}")
    ww = w[w["week_start"] == wk].set_index("scenario")
    c = st.columns(3)
    for col, scen in zip(c, ["forecast", "legacy", "perfect_foresight"]):
        r = ww.loc[scen]
        col.markdown(f"**{SCEN_LABEL[scen]}**")
        col.write(f"{rm(r.cost_rm)} · {r.hours_meeting_sl_pct:.0f}% of hours meet 80/20 · "
                  f"{r.abandoned:,.0f} abandoned")

    shifts = q(f"SELECT date, shift_id, agents FROM roster_shifts WHERE week_start = '{wk}' AND scenario = 'forecast'")
    order = q("SELECT shift_id, start_hour, end_hour, unpaid_break_hour FROM shift_templates")
    shift_label = {r.shift_id: f"{r.shift_id} {r.start_hour:02d}-{r.end_hour:02d}" for r in order.itertuples()}
    piv = shifts.pivot(index="shift_id", columns="date", values="agents").reindex(order["shift_id"])
    piv.columns = [f"{pd.Timestamp(d):%a %d}" for d in piv.columns]
    fig = go.Figure()
    for i, sid in enumerate(order["shift_id"]):
        fig.add_bar(x=piv.columns, y=piv.loc[sid], name=shift_label[sid], marker_color=SLOT[i],
                    marker_line=dict(color="white", width=2))
    style(fig, 400, title=dict(text="Agents per shift pattern (optimised, forecast-based)", font=dict(size=14)),
          barmode="stack", yaxis_title="agents starting a shift", bargap=0.45)
    st.plotly_chart(fig, width="stretch")
    st.markdown("**Shift plan to publish** (agents starting each shift, per day)")
    tbl = piv.copy()
    tbl.index = [shift_label[s] for s in tbl.index]
    tbl.loc["Total agents"] = tbl.sum()
    st.dataframe(tbl, width="stretch")
    r = ww.loc["forecast"]
    st.caption(f"{r.ft_shifts} full-time and {r.pt_shifts} part-time shifts · part-time share of paid hours "
               f"{r.pt_hours_share:.0%} (cap {POLICY.max_pt_share:.0%}) · unavoidable shortfall "
               f"{r.shortfall_agent_hours:.0f} agent-hours. FT shifts include a 1-hour unpaid break.")

    hourly = q(f"SELECT * FROM roster_hourly WHERE week_start = '{wk}'")
    hourly["label"] = pd.to_datetime(hourly["datetime"]).dt.strftime("%a %H:00")
    day_opts = ["Whole week"] + [f"{pd.Timestamp(d):%a %d %b}" for d in optimisation.week_dates(wk)]
    day = st.radio("Coverage chart", day_opts, index=1, horizontal=True)
    if day != "Whole week":
        hourly = hourly[pd.to_datetime(hourly["date"]).dt.strftime("%a %d %b") == day]
    fc_h = hourly[hourly["scenario"] == "forecast"]
    pf_h = hourly[hourly["scenario"] == "perfect_foresight"]
    lg_h = hourly[hourly["scenario"] == "legacy"]
    fig = go.Figure()
    fig.add_scatter(x=fc_h["label"], y=fc_h["planned_requirement"], name="Requirement (forecast)", mode="lines",
                    line=dict(color=INK_2, width=2, shape="hv"))
    fig.add_scatter(x=pf_h["label"], y=pf_h["planned_requirement"], name="Requirement (actual calls)", mode="lines",
                    line=dict(color=SLOT[2], width=2, shape="hv"))
    fig.add_scatter(x=fc_h["label"], y=fc_h["rostered"], name="Rostered (optimised)", mode="lines",
                    line=dict(color=SLOT[0], width=2, shape="hv"))
    fig.add_scatter(x=lg_h["label"], y=lg_h["rostered"], name="Rostered (legacy)", mode="lines",
                    line=dict(color=SLOT[1], width=2, shape="hv"))
    style(fig, 400, title=dict(text=f"Hour-by-hour coverage vs requirement ({day})", font=dict(size=14)),
          yaxis_title="rostered agents", hovermode="x unified")
    if day == "Whole week":
        day_ticks(fig, fc_h["datetime"], fc_h["label"])
    else:
        fig.update_xaxes(tickvals=list(fc_h["label"]), ticktext=[s[-5:] for s in fc_h["label"]])
    show(fig, fc_h[["datetime", "actual_calls", "planned_requirement", "rostered", "service_level"]]
         .merge(lg_h[["datetime", "rostered", "service_level"]], on="datetime", suffixes=("_optimised", "_legacy"))
         .round(3))

    takeaway(
        f"Planned from the forecast, the optimised roster costs **{1 - fc.cost / leg.cost:.1%} less** than the flat "
        f"roster if full-timers are paid for rostered hours. With fixed salaries that labour saving disappears, and "
        f"what remains is the service. It raises the share of hours meeting 80/20 from **{leg.sl:.0f}% to {fc.sl:.0f}%**. Abandoned calls "
        f"fall by {1 - fc.abandoned / leg.abandoned:.0%}, about {rm(leg.aband_cost - fc.aband_cost)} of avoided "
        f"repeat-call cost. It does this by starting full-timers at staggered times, "
        f"adding 4-hour part-time blocks over the peaks and thinning out the evenings. With perfect knowledge of "
        f"demand, {pf.sl:.1f}% of hours would meet the target. The {pf.sl - fc.sl:.0f}-point gap is the price of "
        f"forecast error, and a small safety buffer closes most of it (page 5).")


# =====================================================================================
# 5. What-if
# =====================================================================================
@st.cache_data(show_spinner=False, max_entries=64)
def what_if(week: str, sl_target: float, threshold: int, shrinkage: float, pt_cap: float, n_ft: int, n_pt: int,
            aht_change: float, buffer: float, salaried: bool, ft_rate: float, pt_rate: float,
            ft_weekly_salary: float) -> dict:
    """Re-plan one week under changed assumptions and score it (plus the legacy roster) on actuals."""
    clean = clean_data().copy()
    calls, aht, _ = planning_inputs()
    clean["avg_handle_time_sec"] = clean["avg_handle_time_sec"] * (1 + aht_change)
    aht = aht * (1 + aht_change)
    policy = POLICY.with_changes(sl_target=sl_target, sl_threshold_sec=threshold, shrinkage=shrinkage,
                                 max_pt_share=pt_cap)
    wf = replace(optimisation.Workforce.from_agents(q("SELECT * FROM agents")), n_ft=n_ft, n_pt=n_pt, ft_rate=ft_rate,
                 pt_rate=pt_rate, ft_weekly_salary=ft_weekly_salary, ft_salaried=salaried)
    shifts = q("SELECT * FROM shift_templates")
    summ, hourly, _ = optimisation.plan_and_score_week(week, clean, calls, aht, shifts, policy, wf, buffer)
    lg_hourly, lg = optimisation.legacy_week(clean[clean["date"].isin(optimisation.week_dates(week))], policy, wf)
    lg = optimisation.weekly_summary(week, "legacy", lg_hourly, lg, policy)
    return {"opt": summ, "legacy": lg, "hourly": hourly}


def page_whatif() -> None:
    st.title("What if the rules change?")
    st.caption("Move the sliders: the selected week is re-planned from the forecast and scored on the actual "
               "calls (takes about a second). The legacy roster is re-scored under the same assumptions.")
    wf0 = q("SELECT * FROM workforce").iloc[0]
    with st.form("whatif"):
        c1, c2, c3 = st.columns(3)
        week = c1.selectbox("Week", WEEKS, index=WEEKS.index("2026-03-02") if "2026-03-02" in WEEKS else 0,
                            format_func=lambda d: f"week of {pd.Timestamp(d):%d %b %Y}")
        sl_target = c1.slider("Service-level target", 0.70, 0.95, float(POLICY.sl_target), 0.05, format="%.2f")
        threshold = c1.slider("Answer threshold (s)", 10, 30, int(POLICY.sl_threshold_sec), 5)
        shrinkage = c2.slider("Shrinkage", 0.20, 0.40, float(POLICY.shrinkage), 0.05, format="%.2f")
        pt_cap = c2.slider("Part-time share cap (paid hours)", 0.0, 0.5, float(POLICY.max_pt_share), 0.05,
                           format="%.2f")
        aht_change = c2.slider("Change in handle time", -0.20, 0.20, 0.0, 0.05, format="%+.2f",
                               help="e.g. -0.10 = a new CRM system cuts AHT by 10%")
        n_ft = c3.slider("Full-time headcount", 50, 110, int(wf0.n_ft), 5)
        n_pt = c3.slider("Part-time headcount", 0, 50, int(wf0.n_pt), 5)
        buffer = c3.slider("Forecast safety buffer", 0.0, 0.15, 0.0, 0.01, format="%.2f",
                           help="plan for this much more than the forecast")
        c1, c2, c3 = st.columns(3)
        salaried = c1.radio("Full-timers are paid", ["for hours rostered", "a fixed salary"],
                            help="With a fixed salary the monthly pay is due whether the shifts are used or not") == "a fixed salary"
        wage_source = c2.radio("Full-time wage from", ["agent file", "DOSM open data"],
                               help="DOSM: clerical median wage from the live API, plus 15% on-costs")
        growth = c3.slider("Wage growth, % (DOSM clerical median)", 0.0, 10.0, 0.0, 0.1,
                           help=f"DOSM clerical wages grew {wf0.dosm_growth_latest:.1%} last year and "
                                f"{wf0.dosm_growth_average:.1%} a year over ten years") / 100
        st.form_submit_button("Re-solve this week", type="primary")
    ft_rate = (wf0.dosm_loaded_hourly_rm if wage_source == "DOSM open data" else wf0.ft_rate) * (1 + growth)
    pt_rate = wf0.pt_rate * (1 + growth)
    salary = (wf0.dosm_clerical_median_rm * ON_COST_FACTOR * 12 / 52 if wage_source == "DOSM open data"
              else wf0.ft_weekly_salary) * (1 + growth)

    base = what_if(week, POLICY.sl_target, int(POLICY.sl_threshold_sec), POLICY.shrinkage, POLICY.max_pt_share,
                   int(wf0.n_ft), int(wf0.n_pt), 0.0, 0.0, False, float(wf0.ft_rate), float(wf0.pt_rate), float(wf0.ft_weekly_salary))
    with st.spinner("Solving the integer program..."):
        res = what_if(week, sl_target, threshold, shrinkage, pt_cap, n_ft, n_pt, aht_change, buffer,
                      salaried, float(ft_rate), float(pt_rate), float(salary))
    o, b, lg = res["opt"], base["opt"], res["legacy"]
    c = st.columns(5)
    c[0].metric("Labour cost (optimised)", rm(o["cost_rm"]), delta(o["cost_rm"] - b["cost_rm"], "{:+,.0f} RM"),
                delta_color="inverse")
    c[1].metric("Hours meeting target", f"{o['hours_meeting_sl_pct']:.0f}%",
                delta(o["hours_meeting_sl_pct"] - b["hours_meeting_sl_pct"], "{:+.0f} pp"))
    c[2].metric("Abandoned calls", f"{o['abandoned']:,.0f}", delta(o["abandoned"] - b["abandoned"], "{:+,.0f}"),
                delta_color="inverse")
    c[3].metric("Legacy: hours meeting", f"{lg['hours_meeting_sl_pct']:.0f}%")
    c[4].metric("Shortfall (agent-hours)", f"{o['shortfall_agent_hours']:.0f}",
                help="hours the optimiser could not cover with the available headcount")
    st.caption(f"Solver status: {o['status']} · {o['ft_shifts']} FT + {o['pt_shifts']} PT shifts · part-time "
               f"{o['pt_hours_share']:.0%} of paid hours · legacy cost {rm(lg['cost_rm'])} · "
               f"rates RM{ft_rate:.2f} and RM{pt_rate:.2f} an hour")

    h = res["hourly"].copy()
    h["label"] = pd.to_datetime(h["datetime"]).dt.strftime("%a %H:00")
    fig = go.Figure()
    fig.add_scatter(x=h["label"], y=h["service_level"] * 100, name="Optimised under these assumptions",
                    mode="lines", line=dict(color=SLOT[0], width=2))
    fig.add_hline(y=sl_target * 100, line=dict(color=INK_2, width=1), annotation_text="target",
                  annotation_font_color=INK_2)
    style(fig, 300, title=dict(text="Service level achieved each hour (actual calls)", font=dict(size=14)),
          yaxis_title="% answered in time", showlegend=False)
    day_ticks(fig, h["datetime"], h["label"])
    fig.update_yaxes(range=[0, 101])
    tbl = h[["datetime", "actual_calls", "planned_requirement", "rostered", "productive", "service_level"]].copy()
    tbl["datetime"] = pd.to_datetime(tbl["datetime"]).dt.strftime("%Y-%m-%d %H:%M")
    show(fig, tbl.round(3))

    st.subheader(f"Cost vs service over all {len(WEEKS)} test weeks")
    fr = q("SELECT * FROM whatif_frontier ORDER BY sl_target")
    bu = q("SELECT * FROM buffer_sensitivity ORDER BY forecast_buffer")
    leg, pf = TOT.loc["legacy"], TOT.loc["perfect_foresight"]
    fig = go.Figure()
    fig.add_scatter(x=fr["cost_rm"] / 1e6, y=fr["hours_meeting_80_pct"], mode="lines+markers+text",
                    name="Raise the SL target used for planning", line=dict(color=SLOT[0], width=2),
                    marker=dict(size=9, line=dict(color="white", width=2)),
                    text=[f"{t:.0%}" for t in fr["sl_target"]], textposition="top left",
                    textfont=dict(color=INK_2, size=11),
                    hovertemplate="target %{text}: RM%{x:.2f}M, %{y:.1f}% of hours meet 80/20<extra></extra>")
    fig.add_scatter(x=bu["cost_rm"] / 1e6, y=bu["hours_meeting_sl_pct"], mode="lines+markers+text",
                    name="Add a forecast safety buffer", line=dict(color=SLOT[2], width=2),
                    marker=dict(size=9, line=dict(color="white", width=2)),
                    text=[f"+{b:.0%}" if b > 0 else "" for b in bu["forecast_buffer"]],
                    textposition="bottom right",
                    textfont=dict(color=INK_2, size=11),
                    hovertemplate="buffer %{text}: RM%{x:.2f}M, %{y:.1f}% of hours meet 80/20<extra></extra>")
    fig.add_scatter(x=[leg.cost / 1e6], y=[leg.sl], mode="markers+text", name="Legacy flat roster",
                    marker=dict(color=SLOT[1], size=12, symbol="diamond", line=dict(color="white", width=2)),
                    text=["Legacy"], textposition="top center", textfont=dict(color=INK, size=12))
    fig.add_scatter(x=[pf.cost / 1e6], y=[pf.sl], mode="markers+text", name="Perfect foresight (upper bound)",
                    marker=dict(color=INK, size=11, symbol="star", line=dict(color="white", width=2)),
                    text=["Perfect foresight"], textposition="top center", textfont=dict(color=INK, size=12))
    style(fig, 440, title=dict(text="Labour cost vs share of hours meeting 80/20 (better = up and to the left)",
                               font=dict(size=14)), xaxis_title="total labour cost, RM million",
          yaxis_title="% of hours meeting 80/20")
    fig.update_yaxes(range=[min(leg.sl, fr["hours_meeting_80_pct"].min()) - 3, 103])
    show(fig, pd.concat([fr.assign(option=lambda d: "SL target " + d["sl_target"].map("{:.0%}".format)),
                         bu.rename(columns={"hours_meeting_sl_pct": "hours_meeting_80_pct"})
                         .assign(option=lambda d: "buffer +" + d["forecast_buffer"].map("{:.0%}".format))])
         [["option", "cost_rm", "hours_meeting_80_pct", "abandoned"]].round(1))

    fc = TOT.loc["forecast"]
    b5 = bu[np.isclose(bu["forecast_buffer"], 0.05)].iloc[0]
    f90 = fr[np.isclose(fr["sl_target"], 0.90)].iloc[0]
    f80 = fr[np.isclose(fr["sl_target"], 0.80)].iloc[0]
    takeaway(
        f"Planning for a **5% forecast buffer** costs {rm(b5.cost_rm - fc.cost)} more over {len(WEEKS)} weeks "
        f"(+{b5.cost_rm / fc.cost - 1:.1%}) and lifts the hours meeting 80/20 from {fc.sl:.0f}% to "
        f"{b5.hours_meeting_sl_pct:.0f}%, while staying {1 - b5.cost_rm / leg.cost:.1%} cheaper than today's roster if "
        f"full-timers are paid for rostered hours. "
        f"Raising the target itself from 80% to 90% would cost a further {rm(f90.cost_rm - f80.cost_rm)} "
        f"(+{f90.cost_rm / f80.cost_rm - 1:.0%}). Use the sliders to test policy before committing to it, for "
        f"example how much a 10% cut in handle time is worth, or how many part-timers the centre really needs.")


# =====================================================================================
# 6. Data & assumptions
# =====================================================================================
def page_data() -> None:
    st.title("Data, assumptions and data quality")
    st.subheader("Sources")
    src = q("SELECT * FROM data_sources")
    desc = {
        "dosm_wages": "DOSM Salaries & Wages Survey (wages_occupation): labour cost basis",
        "dosm_labour_force": "DOSM Labour Force Survey (lfs_month): labour-market tightness",
        "raw_hourly": "Synthetic hourly operations data (documented business rules, seed 42)",
        "agents": "Synthetic agent master list (115 agents)",
        "shift_templates": "Allowed shift patterns (decision options)",
        "cost_parameters": "Policy and cost assumptions (company rules)",
        "holidays": "Kuala Lumpur public holidays 2025-2026 (real)",
    }
    src["description"] = src["table_name"].map(desc)
    src["source"] = src["source"].map({"api": "live API (data.gov.my)", "csv": "CSV in data/raw"})
    st.dataframe(src[["table_name", "description", "source", "rows", "retrieved_at"]], width="stretch", hide_index=True)

    wf = q("SELECT * FROM workforce").iloc[0]
    st.markdown(
        f"**Labour cost from open data.** The DOSM {int(wf.dosm_year)} median monthly wage for clerical support "
        f"workers is **RM{wf.dosm_clerical_median_rm:,.0f}**. Adding 15% employer on-costs (EPF 13% + SOCSO/EIS) "
        f"over 208 paid hours gives **RM{wf.dosm_loaded_hourly_rm:.2f}/h**, which matches the average full-time "
        f"agent cost in the data (RM{wf.ft_rate:.2f}/h). Part-time agents cost RM{wf.pt_rate:.2f}/h.")
    ws = q("SELECT * FROM wage_scenarios WHERE roster = 'recommended'").set_index("scenario")
    st.markdown(
        f"**What wage growth does to the budget.** The DOSM clerical median grew {wf.dosm_growth_latest:.1%} last year "
        f"and {wf.dosm_growth_average:.1%} a year over ten years. One more year at those rates takes the recommended "
        f"roster (5% buffer) from {rm(ws.cost_rm['dosm_median'])} to {rm(ws.cost_rm['dosm_average_growth'])} or "
        f"{rm(ws.cost_rm['dosm_latest_growth'])} over the same {int(ws.weeks.iloc[0])} weeks.")
    c1, c2 = st.columns(2)
    with c1:
        wages = q("SELECT year, occupation, wages_median FROM dosm_wages WHERE occupation IN ('clerical','overall')")
        fig = go.Figure()
        for i, occ in enumerate(["clerical", "overall"]):
            s = wages[wages["occupation"] == occ]
            fig.add_scatter(x=s["year"], y=s["wages_median"], name=f"{occ.title()} median", mode="lines+markers",
                            line=dict(color=SLOT[i], width=2), marker=dict(size=8))
        style(fig, 320, title=dict(text="DOSM median monthly wage (RM)", font=dict(size=14)), hovermode="x unified")
        show(fig, wages.pivot(index="year", columns="occupation", values="wages_median").reset_index())
    with c2:
        lfs = q("SELECT * FROM dosm_labour_force")
        fig = go.Figure(go.Scatter(x=lfs["month"], y=lfs["unemployment_rate"], mode="lines",
                                   line=dict(color=SLOT[0], width=2), name="Unemployment rate"))
        style(fig, 320, title=dict(text="DOSM unemployment rate (%): a tight labour market", font=dict(size=14)),
              showlegend=False)
        fig.update_yaxes(rangemode="tozero")
        show(fig, lfs)

    st.subheader("Data-quality log (cleaning step)")
    st.dataframe(q("SELECT * FROM data_quality_log"), width="stretch", hide_index=True)
    with st.expander("Every individual fix (84 rows)"):
        st.dataframe(q("SELECT * FROM data_quality_fixes"), width="stretch", hide_index=True)

    st.subheader("Business rules and assumptions")
    st.markdown("""
- Centre open 08:00-22:00, 7 days; 14 hourly intervals. Base demand 2,400 weekday calls (Jan 2025), +0.6 % a month.
- Weekday factors Mon 1.15 ... Sun 0.45; public holiday x0.40, next day x1.30; billing days 1-5 x1.20;
  bill-due days 20-22 x1.10; ~1.5 campaign days a month x1.35. Hourly calls are Poisson around a fixed intraday profile.
- Average handle time ~330 s (evenings ~10 % longer). Legacy roster: 30 productive agents on weekdays, 18 on
  weekends/holidays, +/-2 for absences.
- 85 full-time agents (5 x 8 h shifts/week) and 30 part-time (up to 6 x 4 h shifts/week); part-time paid hours
  are capped at 30 % of the total; shrinkage 30 %.
- Abandoned calls = calls x max(0, 0.9 - SL) x 0.35, valued at RM4.50 each (repeat-call / lost-revenue cost).
""")
    st.subheader("Limitations")
    st.markdown("""
- The hourly call data is **synthetic**, built from the rules above, because no public hourly contact-centre data
  exists for Malaysia. The method transfers directly to the company's real ACD export.
- The generator uses the same calendar effects that the Poisson regression estimates, so the forecast error here is
  a best case. Real calls would be harder to predict.
- The labour saving assumes full-timers are paid for the hours they are rostered. With fixed salaries it disappears
  and only the service gain remains (page 4).
- Erlang C ignores abandonment and so slightly overstates the agents needed (a conservative bias).
- Handle time is planned at its 2025 hourly average. Full-time and part-time costs are averages across skill levels.
- Campaign days are treated as known in advance. Unplanned outages would not be, and would need a reactive plan.
- The model chooses **how many** agents work each shift, not **who**. It respects how many agents are available at
  weekends and in the evening in total, but whether named agents can fill the plan still has to be checked.
""")
    with st.expander("Cost and policy parameters (cost_parameters.csv)"):
        st.dataframe(q("SELECT * FROM cost_parameters"), width="stretch", hide_index=True)


{PAGES[0]: page_overview, PAGES[1]: page_forecast, PAGES[2]: page_requirement,
 PAGES[3]: page_roster, PAGES[4]: page_whatif, PAGES[5]: page_data}[page]()
