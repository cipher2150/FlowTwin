"""What-if simulation."""

import pytest

from app.services import simulation


@pytest.fixture(scope="module")
def sim(p2p, p2p_cases):
    params = simulation.learn(p2p, p2p_cases)
    return params, simulation.simulate(params)


def test_baseline_is_calibrated(sim):
    params, base = sim
    assert abs(base["avg_cycle"] / params.observed_cycle - 1) < 0.15


def test_scenarios_move_the_right_way(sim):
    params, base = sim
    fewer = simulation.simulate(params, simulation.Scenario(people={"Approve Payment": 2}))
    automated = simulation.simulate(params, simulation.Scenario(automated={"Approve Payment"}))
    busier = simulation.simulate(params, simulation.Scenario(arrival_change_pct=30))
    assert fewer["avg_waiting"] > base["avg_waiting"]
    assert automated["avg_cycle"] < base["avg_cycle"]
    assert busier["throughput"] > base["throughput"]
    assert simulation.compare(base, automated)[0]["tone"] == "good"
