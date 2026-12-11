# Project plan: Contact-centre staff scheduling (HR / Customer Service Operations)

## 1. Problem statement (for the report's Introduction & Problem sections)

**Company:** A mid-sized Malaysian utility/telco with a customer-service contact centre in Kuala Lumpur, open 08:00–22:00, 7 days a week. Its 115 agents are 85 full-time and 30 part-time.

**Department:** Customer Service Operations, with Human Resources (workforce planning and labour cost).

**Problem:** The centre rosters a flat number of agents (about 30 on the phones on weekdays and 18 on weekends/holidays) regardless of demand. Call volume swings sharply: by hour (peaks at 10–12 and 14–16), by weekday (Monday is busiest), and by billing cycle (days 1–5), public holidays and campaigns. As a result:
- About 20% of open hours miss the service-level target (80% of calls answered within 20 seconds), mostly at the 10:00–12:00 and 15:00 peaks. This causes abandoned calls, repeat calls and complaints.
- Evenings and early mornings are overstaffed, which wastes labour cost.

**Decision the department needs support for:** how many agents on which shifts each day, and the full-time/part-time mix, to meet the service level at the lowest labour cost. Also, what the trade-off is between cost and service level.

## 2. Solution: the model chain

```
DOSM wages API ─┐
KL holidays ────┤
raw hourly CSV ─┴─► Pandas cleaning ─► SQLite (data/roster.db)
                                          │
              ┌───────────────────────────┘
              ▼
 (1) FORECAST hourly calls ──► (2) ERLANG C required agents ──► (3) INTEGER PROGRAM weekly roster
     SARIMA / Holt-Winters /       80/20 service target,            PuLP: min labour cost s.t.
     regression w/ calendar        AHT, shrinkage 30%               hourly coverage, headcount,
     features; baseline =                                           contracts, part-time ≤ 30%
     seasonal naive
              │                              │                                 │
              └──────────────► results tables in SQLite ◄──────────────────────┘
                                          │
                                          ▼
                     Streamlit dashboard (decision support + what-if)
```

1. **Forecasting** (train Jan 2025–Dec 2025, test Jan–Oct 2026). Compare at least two methods with a naive baseline using MAPE, RMSE and MAE. Calendar features are already in the data: day of week, hour, holiday, post-holiday, billing window, bill-due window, campaign.
2. **Erlang C queueing model.** Converts forecast calls and AHT into the productive agents needed per hour for an 80% service level at 20 seconds. Then rostered agents = ceil(required / (1 − 0.30 shrinkage)).
3. **Integer programming** (PuLP + CBC). Decision variables are the number of each of 8 shift templates per day. The model minimises wage cost plus a penalty for understaffing.
4. **Evaluation:** apply the roster built from the *forecast* to the *actual* calls. Compare cost and service level with the legacy flat roster, and with a perfect-foresight roster as an upper bound.

## 3. Validated prototype results (perfect foresight, see `prototype/`)

Sample weeks (actual calls used as if known in advance):

| Week | Optimal cost RM | Legacy cost RM | Saving | Hours meeting SL (legacy) | Hours meeting SL (optimal) |
|---|---|---|---|---|---|
| 2026-03-02 | 52,698 | 54,527 | 3.4% | 66% | 100% |
| 2026-06-01 | 51,861 | 50,746 | −2.2% | 74% | 99% |
| 2026-10-05 | 52,579 | 54,591 | 3.7% | 70% | 100% |

**All 94 weeks** (6 Jan 2025 – 25 Oct 2026, `prototype/prototype_results_all_weeks.csv`; 10 s total solve time, every week solved):

| Metric | Legacy flat roster | Optimised roster |
|---|---|---|
| Total labour cost | RM 5,076,690 | RM 4,548,543 (−10.4%) |
| Hours meeting the 80/20 service level (mean) | 80.1% | 99.8% (worst week 94.8%) |
| Weekly saving range | | −5.6% to +22.6% (median 10.5%) |
| Weeks needing any understaffing | | 12 of 94 (holiday/campaign spikes) |

**The story:** the optimised roster costs about 10% less **and** raises service-level compliance from 80% to almost 100% of hours. It moves staff from quiet evenings to the 10–12 and 14–16 peaks and uses part-timers for short peak blocks. In high-volume 2026 weeks the saving shrinks towards zero, because demand growth means the flat roster was increasingly understaffed. There, the gain is mostly service, not cost. The forecast-based roster will do somewhat worse than perfect foresight. Measuring that gap is part of the evaluation.

## 4. Dashboard pages (Streamlit)

1. **Overview / problem:** KPIs (calls, service level, abandoned calls, labour cost), a heatmap of hour × weekday service level under the legacy roster, and where the misses happen.
2. **Demand forecast:** actual vs forecast, error metrics table, model comparison, and the effect of holidays, billing window and campaigns.
3. **Staffing requirement:** Erlang C curve (agents vs service level for a chosen hour), and required vs legacy agents per hour.
4. **Optimised roster:** pick a week to see shift counts per day (table plus stacked bar), coverage vs requirement chart, and cost and service level against legacy.
5. **What-if:** sliders for service target (70–90%), answer threshold (15–30 s), shrinkage (20–40%), part-time share cap (0–50%), headcount, and AHT change. Shows the re-solved cost and service level, plus a cost-vs-service-level frontier chart.
6. **Data & assumptions:** sources, business rules, data-quality log from cleaning.

## 5. Team split (3 people)

| Member | Owns | Also contributes |
|---|---|---|
| A: Data engineer | `src/data_retrieval.py`, `src/cleaning.py`, `src/database.py`, data-quality log | Report: Dataset & Methodology sections |
| B: Modeller | `src/forecasting.py`, `src/erlang.py`, `src/optimisation.py`, evaluation | Report: Results section |
| C: Dashboard & storytelling | `app/dashboard.py`, charts, slides | Report: Intro, Problem, Conclusion |

## 6. Milestones

1. Data retrieval, cleaning and SQLite load working end to end (`python -m src.pipeline`).
2. Forecast models with test-set metrics.
3. Erlang C plus optimisation run on the forecast for every test week. Results stored in SQLite.
4. Dashboard pages 1–4.
5. What-if page plus the frontier.
6. Report, slides, README with run instructions, GitHub tidy-up.

## 7. Report outline (brief technical report)

1. **Introduction:** the contact centre, why staffing matters (cost, customer experience).
2. **Problem:** the flat roster, evidence from the data (service-level heatmap, % hours missed, idle evening capacity), and the decision to support.
3. **Solution:** architecture diagram (the chain above) and dashboard screenshots.
4. **Methodology/Workflow:** data sources and their relevance (synthetic call data with business rules, DOSM wages API for labour cost, KL holidays), cleaning steps, SQLite schema, forecast method, Erlang C, IP formulation (write it as maths), and assumptions.
5. **Results:** forecast accuracy, cost and service level vs legacy, the forecast vs perfect-foresight gap, what-if insights (e.g. the cost of moving from an 80% to a 90% target).
6. **Conclusion:** recommendation to the department, limitations (synthetic data, Erlang C assumes no abandonment, AHT treated as known), and next steps.

## 8. Slides outline (10–12 slides)

Problem → why it matters → data → pipeline → forecast results → Erlang C idea → optimisation model → results vs legacy → what-if/frontier → live dashboard demo → recommendation → limitations.
