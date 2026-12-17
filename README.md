# Contact-Centre Staff Scheduling: Forecast → Erlang C → Optimised Roster

Group project (SQITK 5043 Business Analytic Programming, 40%). An analytics dashboard for the Customer
Service / HR department of a Kuala Lumpur contact centre. It forecasts hourly call demand, converts the
forecast into staffing requirements with Erlang C, and builds a minimum-cost weekly roster with integer
programming that meets an 80/20 service level (80% of calls answered within 20 s).

## Quick start

Requires Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python -m src.pipeline            # retrieve + clean + SQLite + forecast + optimise  (~2 min)
streamlit run app/dashboard.py    # open http://localhost:8501
pytest -q                         # 22 tests
```

`python -m src.pipeline --offline` skips the DOSM API and uses the CSV copies in `data/raw/`.
`--quick` optimises only every 7th test week, for a fast smoke test.

## What the pipeline does

| Stage | Module | Output tables in `db/roster.db` |
|---|---|---|
| Retrieval: live DOSM open-data API (wages, labour force) with CSV fallback, plus raw CSVs | `src/data_retrieval.py` | `data_sources`, `raw_hourly`, `dosm_*`, `agents`, `shift_templates`, `cost_parameters`, `holidays` |
| Cleaning with Pandas: 25 duplicates dropped, 28 AHT unit errors fixed (÷60), 56 missing call counts imputed; validation checks | `src/cleaning.py` | `clean_hourly`, `data_quality_log`, `data_quality_fixes` |
| Storage via `sqlite3` (explicit schema) | `src/database.py` | all tables |
| Model 1, forecasting: seasonal naive vs Holt-Winters vs Poisson regression; chosen on Oct-Dec 2025, refitted on 2025, tested on Jan-Oct 2026 | `src/forecasting.py` | `forecasts`, `forecast_metrics`, `demand_effects`, `aht_profile`, `model_choice` |
| Model 2, Erlang C: agents needed per hour for 80/20, then ÷ (1 − 30% shrinkage) | `src/erlang.py` | `requirements` |
| Model 3, integer programming (PuLP/CBC): weekly shift counts at minimum cost, within headcount, contracts and weekend/evening availability | `src/optimisation.py` | `roster_shifts`, `roster_hourly`, `roster_weekly` |
| What-if sweeps: service-level target, forecast buffer, full-time pay model (per hour or fixed salary), DOSM wage growth | `src/pipeline.py` | `whatif_frontier`, `buffer_sensitivity`, `pay_model_scenarios`, `wage_scenarios` |

## Headline results (42 test weeks, 5 Jan – 25 Oct 2026)

Forecast accuracy on the test period (hourly calls): Poisson regression **MAPE 8.6%**, Holt-Winters 19.2%, seasonal naive
27.1%. The regression was chosen on the validation period (Oct-Dec 2025), where it scored 8.5% against 14.5% and 22.2%.

With full-timers paid for the hours they are rostered:

| Roster | Labour cost | Hours meeting 80/20 | Abandoned calls |
|---|---|---|---|
| Legacy flat roster | RM 2,297,033 | 76.5% | 58,162 |
| **Optimised, planned on the forecast** | **RM 2,136,373 (−7.0%)** | **86.8%** | **12,118 (−79%)** |
| Optimised + 5% forecast buffer | RM 2,237,116 (−2.6%) | 92.5% | 6,961 |
| Optimised, perfect foresight (upper bound) | RM 2,117,658 (−7.8%) | 99.6% | 6,391 |

With full-timers on a fixed salary (monthly base pay plus 15% on-costs, rosters optimised again):

| Roster | Labour cost | Hours meeting 80/20 | Labour + abandoned calls (RM 4.50 each) |
|---|---|---|---|
| Legacy, extra hours at the part-time rate | RM 2,676,291 | 76.5% | RM 2,938,021 |
| Optimised + 5% forecast buffer | RM 2,801,115 (+4.7%) | 93.1% | RM 2,829,798 (−3.7%) |

So the labour saving depends on how full-timers are paid, and the service gain does not.

The roster is always planned on the forecast and scored on the calls that actually arrived.

## Dashboard pages

1. Overview: the problem (service-level heatmap, agents needed vs provided)
2. Demand forecast (model comparison, actual vs forecast, calendar effects)
3. Staffing requirement (interactive Erlang C curve, requirement by hour)
4. Optimised roster (cost and service vs legacy, fixed-salary comparison, shift plan per week, coverage)
5. What-if analysis (re-solves one week live, including pay model and DOSM wages; cost vs service frontier)
6. Data & assumptions (sources, DOSM cross-check, data-quality log, limitations)

## Docs

- `docs/assignment_brief.md`: marking brief
- `docs/DATA.md`: sources, business rules, data dictionary

Other scripts: `python scripts/generate_contact_centre_data.py` regenerates the synthetic data (identical,
seed 42).
With the dashboard running, `powershell -ExecutionPolicy Bypass -File scripts/capture_dashboard.ps1 -OutDir docs/screenshots`
re-captures the six pages in headless Microsoft Edge (Windows) for the report and slides.
