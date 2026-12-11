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

python -m src.pipeline            # retrieve + clean + SQLite + forecast + optimise  (~35 s)
streamlit run app/dashboard.py    # open http://localhost:8501
pytest -q                         # 18 tests
```

`python -m src.pipeline --offline` skips the DOSM API and uses the CSV copies in `data/raw/`.
`--quick` optimises only every 7th test week, for a fast smoke test.

## What the pipeline does

| Stage | Module | Output tables in `db/roster.db` |
|---|---|---|
| Retrieval: live DOSM open-data API (wages, CPI, labour force) with CSV fallback, plus raw CSVs | `src/data_retrieval.py` | `data_sources`, `raw_hourly`, `dosm_*`, `agents`, `shift_templates`, `cost_parameters`, `holidays` |
| Cleaning with Pandas: 25 duplicates dropped, 28 AHT unit errors fixed (÷60), 56 missing call counts imputed; validation checks | `src/cleaning.py` | `clean_hourly`, `data_quality_log`, `data_quality_fixes` |
| Storage via `sqlite3` (explicit schema) | `src/database.py` | all tables |
| Model 1, forecasting: seasonal naive vs Holt-Winters vs Poisson regression; train 2025, test Jan-Oct 2026 | `src/forecasting.py` | `forecasts`, `forecast_metrics`, `demand_effects`, `aht_profile`, `model_choice` |
| Model 2, Erlang C: agents needed per hour for 80/20, then ÷ (1 − 30% shrinkage) | `src/erlang.py` | `requirements` |
| Model 3, integer programming (PuLP/CBC): weekly shift counts at minimum cost | `src/optimisation.py` | `roster_shifts`, `roster_hourly`, `roster_weekly` |
| What-if sweeps: service-level target frontier, forecast safety buffer | `src/pipeline.py` | `whatif_frontier`, `buffer_sensitivity` |

## Headline results (42 test weeks, 5 Jan – 25 Oct 2026)

Forecast accuracy (hourly calls): Poisson regression **MAPE 8.6%**, Holt-Winters 19.2%, seasonal naive 27.1%.

| Roster | Labour cost | Hours meeting 80/20 | Abandoned calls |
|---|---|---|---|
| Legacy flat roster | RM 2,297,033 | 76.5% | 58,169 |
| **Optimised, planned on the forecast** | **RM 2,136,649 (−7.0%)** | **87.0%** | **11,896 (−80%)** |
| Optimised + 5% forecast buffer | RM 2,237,756 (−2.6%) | 92.5% | — |
| Optimised, perfect foresight (upper bound) | RM 2,113,467 (−8.0%) | 99.7% | 6,434 |

The roster is always planned on the forecast and scored on the calls that actually arrived.

## Dashboard pages

1. Overview: the problem (service-level heatmap, agents needed vs provided)
2. Demand forecast (model comparison, actual vs forecast, calendar effects)
3. Staffing requirement (interactive Erlang C curve, requirement by hour)
4. Optimised roster (cost and service vs legacy, shift plan per week, coverage)
5. What-if analysis (re-solves one week live; cost vs service frontier)
6. Data & assumptions (sources, DOSM cross-check, data-quality log, limitations)

## Docs

- `docs/assignment_brief.md`: marking brief
- `docs/PROJECT_PLAN.md`: problem, solution, prototype results, dashboard, team split, report and slide outlines
- `docs/DATA.md`: sources, business rules, data dictionary
- `CLAUDE.md`: build instructions and modelling decisions

Other scripts: `python scripts/generate_contact_centre_data.py` regenerates the synthetic data (identical,
seed 42); `python prototype/roster_ip_prototype.py --all` runs the original validated prototype.
With the dashboard running, `powershell -ExecutionPolicy Bypass -File scripts/capture_dashboard.ps1 -OutDir docs/screenshots`
re-captures the six pages in headless Microsoft Edge (Windows) for the report and slides.
