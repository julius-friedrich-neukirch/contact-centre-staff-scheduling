"""Project paths and policy constants.

Every policy number (service-level target, shrinkage, part-time cap, ...) is read from
``data/raw/cost_parameters.csv`` so that the department can change a rule in one place.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
DB_DIR = ROOT / "db"
DB_PATH = DB_DIR / "roster.db"

OPEN_HOURS = list(range(8, 22))          # interval start hours 08:00 ... 21:00
SELECT_TRAIN_END = "2025-09-30"          # model selection: fit on Jan-Sep 2025 ...
VALID_START = "2025-10-01"               # ... and compare the models on Oct-Dec 2025
TRAIN_END = "2025-12-31"                 # the final models are refitted on all of 2025
TEST_START = "2026-01-01"                # and tested once on Jan-Oct 2026
SHORTFALL_PENALTY_RM = 500.0             # cost per uncovered agent-hour in the optimiser
FT_SHIFT_HOURS = 8                       # paid hours of one full-time shift
ON_COST_FACTOR = 1.15                    # employer on-costs: EPF 13% + SOCSO/EIS ~2%
EVENING_AFTER = 19                       # a shift ending after 19:00 needs evening-available agents

DOSM_API = "https://api.data.gov.my/data-catalogue"


@dataclass(frozen=True)
class Policy:
    """Policy and cost parameters used by Erlang C and the optimiser."""

    sl_target: float
    sl_threshold_sec: float
    shrinkage: float
    max_pt_share: float
    ft_shifts_per_week: int
    pt_shifts_per_week: int
    abandon_cost_rm: float

    def with_changes(self, **kwargs) -> "Policy":
        """Return a copy with some parameters changed (used by the what-if analysis)."""
        return replace(self, **kwargs)


def load_parameters(path: Path = RAW_DIR / "cost_parameters.csv") -> dict[str, float]:
    """Read ``cost_parameters.csv`` into a ``{parameter: value}`` dict."""
    df = pd.read_csv(path)
    return dict(zip(df["parameter"], df["value"].astype(float)))


def load_policy(path: Path = RAW_DIR / "cost_parameters.csv") -> Policy:
    """Build the :class:`Policy` from ``cost_parameters.csv``."""
    p = load_parameters(path)
    return Policy(
        sl_target=p["service_level_target"],
        sl_threshold_sec=p["service_level_threshold_sec"],
        shrinkage=p["shrinkage_rate"],
        max_pt_share=p["max_part_time_share"],
        ft_shifts_per_week=int(p["ft_shifts_per_week"]),
        pt_shifts_per_week=int(p["pt_shifts_per_week"]),
        abandon_cost_rm=p["abandon_cost_rm"],
    )
