"""Erlang C (M/M/N) queueing model: service level and required agents.

Refactored from the validated prototype (``prototype/roster_ip_prototype.py``).
Known value used in the tests: 300 calls/h, 330 s AHT, 80/20 target -> 33 agents.
"""
from __future__ import annotations

import math

import numpy as np


def erlang_c_wait_probability(calls: float, aht: float, agents: int, interval: int = 3600) -> float:
    """Probability that an arriving call has to wait (Erlang C formula).

    Args:
        calls: calls arriving in the interval.
        aht: average handle time in seconds.
        agents: productive agents on the phones.
        interval: interval length in seconds (one hour).
    """
    a = calls * aht / interval                     # offered load in Erlangs
    n = int(agents)
    if n <= a:
        return 1.0
    s, term = 0.0, 1.0                             # sum_{k<n} a^k / k!, computed iteratively
    for k in range(n):
        if k > 0:
            term *= a / k
        s += term
    term_n = term * a / n                          # a^n / n!
    top = term_n * n / (n - a)
    return top / (s + top)


def service_level(calls: float, aht: float, agents: int, threshold_sec: float = 20,
                  interval: int = 3600) -> float:
    """Share of calls answered within ``threshold_sec`` seconds (Erlang C).

    Returns 1.0 when there are no calls and 0.0 when the queue is unstable
    (agents <= offered load).
    """
    if calls <= 0:
        return 1.0
    a = calls * aht / interval
    n = int(agents)
    if n <= a:
        return 0.0
    pw = erlang_c_wait_probability(calls, aht, n, interval)
    return 1 - pw * math.exp(-(n - a) * threshold_sec / aht)


def required_agents(calls: float, aht: float, target: float = 0.80, threshold_sec: float = 20) -> int:
    """Smallest number of productive agents that reaches the service-level target."""
    if calls <= 0:
        return 1
    n = max(1, math.ceil(calls * aht / 3600))
    while service_level(calls, aht, n, threshold_sec) < target:
        n += 1
    return n


def rostered_requirement(required_productive: int, shrinkage: float) -> int:
    """Agents to roster so that ``required_productive`` are on the phones after shrinkage.

    An integer requirement is used on purpose: a fractional one caused service-level misses
    in the prototype tests.
    """
    return int(math.ceil(required_productive / (1 - shrinkage) - 1e-9))


def productive_from_rostered(rostered: float, shrinkage: float) -> int:
    """Productive agents available from a rostered headcount (rounded down)."""
    return int(np.floor(rostered * (1 - shrinkage) + 1e-6))


def abandoned_calls(calls: float, sl: float) -> float:
    """Abandoned-call estimate, using the same business rule as the data generator."""
    return calls * max(0.0, 0.9 - sl) * 0.35


def service_level_curve(calls: float, aht: float, threshold_sec: float = 20,
                        max_extra: int = 15) -> list[tuple[int, float]]:
    """(agents, service level) pairs around the minimum stable staffing, for charts."""
    start = max(1, math.floor(calls * aht / 3600))
    return [(n, service_level(calls, aht, n, threshold_sec)) for n in range(start, start + max_extra + 1)]
