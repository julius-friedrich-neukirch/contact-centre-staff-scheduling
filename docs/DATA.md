# Data: sources, business rules and dictionary

## Sources and relevance

| File (`data/raw/`) | Type | Source | Why it is relevant |
|---|---|---|---|
| `contact_centre_hourly_raw.csv` | Synthetic (student-built) | `scripts/generate_contact_centre_data.py`, seed 42 | Core operational data: hourly demand, handling time and legacy staffing. No public Malaysian hourly call-centre data exists, so it is generated from documented business rules (allowed by the brief) |
| `agents.csv` | Synthetic | same script | Workforce supply and cost (115 agents) |
| `shift_templates.csv` | Synthetic | same script | Allowed shift patterns: the decision options for the optimiser |
| `cost_parameters.csv` | Policy assumptions | same script; service target, shrinkage, part-time cap, contract shifts, abandonment cost | Every policy number the models use |
| `kl_public_holidays_2025_2026.csv` | Real | Kuala Lumpur public-holiday lists (holidaydb.com, cross-checked with officeholidays.com); replacement days included | Holidays drive demand dips and post-holiday spikes |
| `dosm_wages_by_occupation.csv` | Real, open data | DOSM Salaries & Wages Survey via `https://api.data.gov.my/data-catalogue?id=wages_occupation` (both sexes, RM/month, 2010–2025) | Sets realistic agent labour cost: 2025 median for *clerical support workers* = RM2,693 |
| `dosm_labour_force_monthly.csv` | Real, open data | DOSM Labour Force Survey via `?id=lfs_month`, 2018–Sep 2026 | Labour-market tightness (about 3% unemployment), which supports the hiring/part-time discussion |

The DOSM files were retrieved on 25 Nov 2026 and checked row by row against the live API (counts and value checksums matched). The project code re-fetches them live, with these CSVs as a fallback.

## Business rules behind the synthetic data

1. The centre serves a utility/telco customer base in KL and is open 08:00–22:00, 7 days a week (14 hourly intervals, labelled 8–21).
2. Base demand is 2,400 calls on a weekday in Jan 2025, growing 0.6% a month.
3. Day-of-week factors: Mon 1.15, Tue 1.05, Wed 1.00, Thu 1.00, Fri 0.95, Sat 0.65, Sun 0.45.
4. Public holiday ×0.40. The day after a holiday (unless it is itself a holiday) ×1.30.
5. Bills are issued on the 1st, so days 1–5 get ×1.20. Due-date reminders on days 20–22 get ×1.10.
6. About 1.5 campaign or outage days a month (random weekdays) get ×1.35.
7. Day-level noise is Normal(1, 0.05). Hourly calls are Poisson around the intraday profile (shares 3, 7, 10, 11, 9, 7, 9, 10, 9, 8, 6, 5, 4, 2 for hours 8–21).
8. Average handle time (AHT) is Normal(330 s × hour factor, 20 s), with evenings about 10% longer.
9. Legacy roster: 30 productive agents on the phones on weekdays and 18 on weekends/holidays, ±2 for absences.
10. Service level comes from Erlang C (M/M/N) with a 20-second threshold. Abandoned calls ≈ calls × max(0, 0.9 − SL) × 0.35.
11. Labour cost: full-time = DOSM clerical median RM2,693 × skill multiplier (0.9 / 1.0 / 1.2) × Normal(1, 0.05), × 1.15 employer on-costs (EPF 13% + SOCSO/EIS), ÷ (26 days × 8 h) ≈ RM14.95/h. Part-time = RM10/h × skill multiplier ≈ RM10.4/h.
12. Workforce: 85 full-time (5 × 8 h shifts per week) and 30 part-time (up to 6 × 4 h shifts per week). Part-time hours are capped at 30% of total paid hours (company policy). Shrinkage is 30%.

## Planted data-quality issues (the cleaning step must find and fix these)

| Issue | Count | Suggested fix |
|---|---|---|
| Exact duplicate rows (double export) | 25 | `drop_duplicates()` |
| Missing `calls_offered` (logging outage) | 56 | Scale the same day's calls by the intraday profile of Jan-Sep 2025 |
| `avg_handle_time_sec` in the wrong unit (×60) | 28 | Values > 1000 → divide by 60 |

## Column dictionary: `contact_centre_hourly_raw.csv`

| Column | Meaning |
|---|---|
| datetime, date, hour | Interval start (`hour` 8–21) |
| day_of_week, is_weekend | Calendar |
| is_public_holiday, holiday_name, is_post_holiday | KL holiday calendar effects |
| billing_window, bill_due_window | Day 1–5 and day 20–22 flags |
| campaign_or_incident | Planned campaign / known incident day |
| calls_offered | Calls arriving in the hour (target for forecasting) |
| avg_handle_time_sec | Mean talk + wrap time |
| agents_on_floor | Productive agents on the phones under the legacy roster |
| service_level_20s | Share answered within 20 s (Erlang C) under the legacy roster |
| calls_abandoned | Estimated abandoned calls |

## `agents.csv`

agent_id, contract (full_time/part_time), skill_level, monthly_base_rm (FT only), loaded_hourly_cost_rm, max_hours_per_week, weekend_available, evening_available, tenure_months.
The model uses the availability flags in total, as a cap on how many agents it can roster at weekends and on shifts ending after 19:00 (weekend: 58 FT / 25 PT, weekday evening: 38 / 25, weekend evening: 25 / 21). It does not assign named agents. The fixed-salary scenario uses `monthly_base_rm` plus 15% on-costs; the hourly scenario uses the average `loaded_hourly_cost_rm`.

## `shift_templates.csv`

| shift_id | contract | hours | unpaid break | paid h |
|---|---|---|---|---|
| FT_E | FT | 08–17 | 12:00 | 8 |
| FT_M | FT | 09–18 | 13:00 | 8 |
| FT_L | FT | 10–19 | 14:00 | 8 |
| FT_A | FT | 13–22 | 17:00 | 8 |
| PT_AM | PT | 09–13 | none | 4 |
| PT_MID | PT | 11–15 | none | 4 |
| PT_PM | PT | 14–18 | none | 4 |
| PT_EVE | PT | 18–22 | none | 4 |
