"""Erlang C sanity checks."""
import pytest

from src import erlang


def test_known_requirement_300_calls():
    # validated in the prototype: 300 calls/h, 330 s AHT, 80/20 -> 33 productive agents
    assert erlang.required_agents(300, 330, 0.80, 20) == 33


def test_required_agents_is_minimal():
    n = erlang.required_agents(300, 330, 0.80, 20)
    assert erlang.service_level(300, 330, n) >= 0.80
    assert erlang.service_level(300, 330, n - 1) < 0.80


def test_service_level_increases_with_agents():
    levels = [erlang.service_level(200, 330, n) for n in range(19, 40)]
    assert all(b >= a for a, b in zip(levels, levels[1:]))


def test_unstable_queue_and_no_calls():
    assert erlang.service_level(300, 330, 27) == 0.0      # 27.5 Erlangs offered, 27 agents
    assert erlang.service_level(0, 330, 5) == 1.0


@pytest.mark.parametrize("target", [0.7, 0.8, 0.9])
def test_higher_target_needs_more_agents(target):
    assert erlang.required_agents(250, 330, target) <= erlang.required_agents(250, 330, target + 0.05)


def test_shrinkage_rounding():
    assert erlang.rostered_requirement(33, 0.30) == 48            # 33 / 0.7 = 47.1 -> 48
    assert erlang.rostered_requirement(28, 0.30) == 40            # exact: 40
    assert erlang.productive_from_rostered(48, 0.30) == 33
