"""
Generates a realistic synthetic dataset for Option 7 (staff scheduling):
the Customer Service contact centre of a mid-sized Malaysian utility/telco in Kuala Lumpur.

Every number below is a stated business rule or assumption (see ASSUMPTIONS in README).
Run from the project root:  python scripts/generate_contact_centre_data.py
(seed fixed -> identical output every run; writes into data/raw/)
"""
import math
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
OUT = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT.mkdir(parents=True, exist_ok=True)

START, END = "2025-01-01", "2026-10-31"
OPEN_HOURS = range(8, 22)            # intervals 08:00 ... 21:00 (centre open 08:00-22:00, 7 days)

# ---- Kuala Lumpur public holidays (source: holidaydb.com KL lists, cross-checked with
#      officeholidays / gazette summaries; replacement days included) -----------------
HOLIDAYS = {
    "2025-01-01": "New Year's Day", "2025-01-29": "Chinese New Year", "2025-01-30": "Chinese New Year Day 2",
    "2025-02-01": "Federal Territory Day", "2025-02-11": "Thaipusam", "2025-03-18": "Nuzul Al-Quran",
    "2025-03-31": "Hari Raya Aidilfitri", "2025-04-01": "Hari Raya Aidilfitri Day 2", "2025-05-01": "Labour Day",
    "2025-05-12": "Wesak Day", "2025-06-02": "Agong's Birthday", "2025-06-07": "Hari Raya Haji",
    "2025-06-27": "Awal Muharram", "2025-08-31": "National Day", "2025-09-01": "National Day (replacement)",
    "2025-09-05": "Prophet Muhammad's Birthday", "2025-09-15": "Malaysia Day special holiday",
    "2025-09-16": "Malaysia Day", "2025-10-20": "Deepavali", "2025-12-25": "Christmas Day",
    "2026-01-01": "New Year's Day", "2026-02-01": "Thaipusam / Federal Territory Day",
    "2026-02-02": "Thaipusam / FT Day (replacement)", "2026-02-17": "Chinese New Year",
    "2026-02-18": "Chinese New Year Day 2", "2026-03-07": "Nuzul Al-Quran", "2026-03-20": "Hari Raya Aidilfitri",
    "2026-03-21": "Hari Raya Aidilfitri Day 2", "2026-05-01": "Labour Day", "2026-05-27": "Hari Raya Haji",
    "2026-05-31": "Wesak Day", "2026-06-01": "Agong's Birthday", "2026-06-17": "Awal Muharram",
    "2026-08-25": "Prophet Muhammad's Birthday", "2026-08-31": "National Day", "2026-09-16": "Malaysia Day",
    "2026-11-08": "Deepavali", "2026-12-25": "Christmas Day",
}

# ---- Business rules -------------------------------------------------------------------
BASE_DAILY_CALLS = 2400                      # weekday calls at start of 2025
MONTHLY_GROWTH = 0.006                       # +0.6% per month (customer base growth)
DOW_FACTOR = {0: 1.15, 1: 1.05, 2: 1.00, 3: 1.00, 4: 0.95, 5: 0.65, 6: 0.45}   # Mon busiest
HOLIDAY_FACTOR, POST_HOLIDAY_FACTOR = 0.40, 1.30
BILLING_WINDOW_FACTOR = 1.20                 # bills issued on the 1st -> days 1-5 heavier
BILL_DUE_FACTOR = 1.10                       # due-date reminders days 20-22
CAMPAIGN_FACTOR = 1.35                       # marketing campaign / outage days
# intraday share of daily calls (sums to 1): morning & post-lunch peaks
HOUR_PROFILE = np.array([3, 7, 10, 11, 9, 7, 9, 10, 9, 8, 6, 5, 4, 2], dtype=float)
HOUR_PROFILE /= HOUR_PROFILE.sum()
AHT_MEAN_SEC = 330                           # average handle time 5.5 min
AHT_HOUR_ADJ = {8: 0.95, 9: 1.0, 12: 1.05, 13: 1.05, 18: 1.08, 19: 1.10, 20: 1.10, 21: 1.10}
SL_TARGET, SL_SECONDS = 0.80, 20             # 80% of calls answered within 20 s
LEGACY_FLAT_AGENTS = {"weekday": 30, "weekend": 18}   # current rule-of-thumb roster on the floor


def erlang_c_service_level(calls, aht, agents, t=SL_SECONDS, interval=3600):
    """Probability a call is answered within t seconds (Erlang C, M/M/N queue)."""
    if calls <= 0:
        return 1.0
    a = calls * aht / interval                  # offered load in Erlangs
    n = int(agents)
    if n <= a:
        return 0.0
    s, term = 0.0, 1.0
    for k in range(n):
        if k > 0:
            term *= a / k
        s += term
    term_n = term * a / n if n > 0 else 1.0
    pw = term_n * (n / (n - a)) / (s + term_n * (n / (n - a)))   # prob of waiting
    return 1 - pw * math.exp(-(n - a) * t / aht)


def required_agents(calls, aht, target=SL_TARGET):
    n = max(1, math.ceil(calls * aht / 3600))
    while erlang_c_service_level(calls, aht, n) < target:
        n += 1
    return n


# ---- Campaign / incident days: ~1-2 random weekdays per month ---------------------------
days = pd.date_range(START, END, freq="D")
weekdays = [d for d in days if d.dayofweek < 5 and d.strftime("%Y-%m-%d") not in HOLIDAYS]
campaign_days = set(pd.Series(weekdays).sample(n=int(len(days) / 30 * 1.5), random_state=7).dt.strftime("%Y-%m-%d"))

rows = []
for d in days:
    ds = d.strftime("%Y-%m-%d")
    months_elapsed = (d.year - 2025) * 12 + (d.month - 1)
    is_hol = ds in HOLIDAYS
    prev = (d - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    post_hol = (not is_hol) and prev in HOLIDAYS
    billing = 1 <= d.day <= 5
    due = 20 <= d.day <= 22
    campaign = ds in campaign_days

    daily = BASE_DAILY_CALLS * (1 + MONTHLY_GROWTH) ** months_elapsed * DOW_FACTOR[d.dayofweek]
    daily *= HOLIDAY_FACTOR if is_hol else 1
    daily *= POST_HOLIDAY_FACTOR if post_hol else 1
    daily *= BILLING_WINDOW_FACTOR if billing else 1
    daily *= BILL_DUE_FACTOR if due else 1
    daily *= CAMPAIGN_FACTOR if campaign else 1
    daily *= rng.normal(1, 0.05)                # day-level randomness

    weekend_or_hol = d.dayofweek >= 5 or is_hol
    legacy = LEGACY_FLAT_AGENTS["weekend" if weekend_or_hol else "weekday"]

    for i, h in enumerate(OPEN_HOURS):
        calls = int(rng.poisson(daily * HOUR_PROFILE[i]))
        aht = max(150, rng.normal(AHT_MEAN_SEC * AHT_HOUR_ADJ.get(h, 1.0), 20))
        on_floor = max(1, legacy + int(rng.integers(-2, 3)))      # absences / late arrivals
        sl = erlang_c_service_level(calls, aht, on_floor)
        rows.append({
            "datetime": f"{ds} {h:02d}:00", "date": ds, "hour": h,
            "day_of_week": d.day_name(), "is_weekend": int(d.dayofweek >= 5),
            "is_public_holiday": int(is_hol), "holiday_name": HOLIDAYS.get(ds, ""),
            "is_post_holiday": int(post_hol), "billing_window": int(billing),
            "bill_due_window": int(due), "campaign_or_incident": int(campaign),
            "calls_offered": calls, "avg_handle_time_sec": round(aht, 1),
            "agents_on_floor": on_floor,          # productive agents taking calls (excl. shrinkage)
            "service_level_20s": round(sl, 3),
            "calls_abandoned": int(round(calls * max(0.0, 0.9 - sl) * 0.35)),
        })

df = pd.DataFrame(rows)

# ---- Inject realistic data-quality issues for the cleaning step (~1%) -------------------
dirty = df.copy()
idx = dirty.sample(frac=0.006, random_state=1).index
dirty.loc[idx, "calls_offered"] = np.nan                      # missing values (system outage)
idx = dirty.sample(frac=0.003, random_state=2).index
dirty.loc[idx, "avg_handle_time_sec"] = dirty.loc[idx, "avg_handle_time_sec"] * 60   # minutes logged as seconds*60
dup = dirty.sample(n=25, random_state=3)                      # duplicated export rows
dirty = pd.concat([dirty, dup]).sort_values("datetime").reset_index(drop=True)
dirty.to_csv(OUT / "contact_centre_hourly_raw.csv", index=False)

# ---- Agents master list -----------------------------------------------------------------
# Cost basis: DOSM 2025 median monthly wage for 'clerical support workers' = RM2,693
# (dosm_wages_by_occupation.csv). Employer EPF 13% + SOCSO/EIS ~2% -> loaded cost.
FT_MONTHLY_BASE = 2693
agents = []
for i in range(1, 116):
    ft = i <= 85
    skill = rng.choice(["junior", "intermediate", "senior"], p=[0.4, 0.4, 0.2])
    mult = {"junior": 0.9, "intermediate": 1.0, "senior": 1.2}[skill]
    if ft:
        base = round(FT_MONTHLY_BASE * mult * rng.normal(1, 0.05), -1)
        hourly = round(base * 1.15 / (26 * 8), 2)
    else:
        base = None
        hourly = round(10.0 * mult, 2)                         # part-time hourly rate RM10 (above min. wage)
    agents.append({
        "agent_id": f"A{i:03d}", "contract": "full_time" if ft else "part_time",
        "skill_level": skill, "monthly_base_rm": base, "loaded_hourly_cost_rm": hourly,
        "max_hours_per_week": 45 if ft else 24,
        "weekend_available": int(rng.random() < (0.6 if ft else 0.85)),
        "evening_available": int(rng.random() < (0.5 if ft else 0.8)),
        "tenure_months": int(rng.integers(1, 96 if ft else 36)),
    })
pd.DataFrame(agents).to_csv(OUT / "agents.csv", index=False)

# ---- Shift templates --------------------------------------------------------------------
shifts = [
    ("FT_E", "full_time", 8, 17, 12), ("FT_M", "full_time", 9, 18, 13),
    ("FT_L", "full_time", 10, 19, 14), ("FT_A", "full_time", 13, 22, 17),
    ("PT_AM", "part_time", 9, 13, None), ("PT_MID", "part_time", 11, 15, None),
    ("PT_PM", "part_time", 14, 18, None), ("PT_EVE", "part_time", 18, 22, None),
]
pd.DataFrame([{
    "shift_id": s, "contract": c, "start_hour": a, "end_hour": b,
    "unpaid_break_hour": br if br is not None else "", "paid_hours": (b - a) - (1 if br is not None else 0),
} for s, c, a, b, br in shifts]).to_csv(OUT / "shift_templates.csv", index=False)

# ---- Cost & policy parameters -----------------------------------------------------------
pd.DataFrame([
    ("service_level_target", 0.80, "share of calls answered within threshold"),
    ("service_level_threshold_sec", 20, "answer-time threshold, seconds"),
    ("shrinkage_rate", 0.30, "share of paid time not on phones (breaks, training, leave)"),
    ("overtime_multiplier", 1.5, "Employment Act 1955 normal-day OT rate"),
    ("public_holiday_multiplier", 3.0, "Employment Act 1955 PH work rate (approx., for costing)"),
    ("rest_day_multiplier", 2.0, "Employment Act 1955 rest-day rate (approx., for costing)"),
    ("minimum_wage_monthly_rm", 1700, "National minimum wage from Feb 2025"),
    ("max_consecutive_days", 6, "company rule"),
    ("max_part_time_share", 0.30, "company policy: part-time paid hours <= 30% of all paid hours"),
    ("ft_shifts_per_week", 5, "full-time agents work 5 shifts (40 paid h) per week"),
    ("pt_shifts_per_week", 6, "part-time agents work up to 6 x 4h shifts per week"),
    ("abandon_cost_rm", 4.50, "assumed lost revenue / repeat-call cost per abandoned call"),
], columns=["parameter", "value", "note"]).to_csv(OUT / "cost_parameters.csv", index=False)

pd.DataFrame([{"date": k, "holiday_name": v} for k, v in HOLIDAYS.items()]).to_csv(OUT / "kl_public_holidays_2025_2026.csv", index=False)

print("hourly rows:", len(dirty), "| sample required agents (300 calls, 330s AHT):", required_agents(300, 330))
print("share of hours missing SL target under legacy roster:", round((df.service_level_20s < SL_TARGET).mean(), 3))
