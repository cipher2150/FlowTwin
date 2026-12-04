"""Prediction and simulation."""

import pytest

from app.services import kpis, loader, prediction, simulation
from tests.conftest import DATA, tiny_log


@pytest.fixture(scope="module")
def model(p2p, p2p_cases):
    return prediction.train(p2p, p2p_cases, source="test")


def test_model_has_signal(model):
    assert model["metrics"]["auc"] > 0.65
    assert model["metrics"]["mae_days"] < 10


def test_open_cases_ranked_and_explained(model):
    open_df, _ = loader.load_log(DATA / "purchase_to_pay_open_cases.csv")
    scores = prediction.score_open_cases(model, open_df)
    assert len(scores) == 200
    assert scores["risk"].is_monotonic_decreasing
    assert scores.iloc[0]["explanation"].startswith("High risk because")
    assert set(scores["level"]) <= {"high", "medium", "low"}


def test_tiny_log_refuses_to_train():
    df, _ = loader.apply_mapping(tiny_log(), loader.guess_mapping(tiny_log()))
    with pytest.raises(prediction.ModelError):
        prediction.train(df, kpis.case_table(df)[0], source="test")


def test_split_open_cases(p2p):
    truncated = p2p[~((p2p["case_id"] == "PO-100001") & (p2p["activity"] == "Pay Invoice"))]
    _, open_df, ends = prediction.split_open_cases(truncated)
    assert "Pay Invoice" in ends
    assert "PO-100001" in set(open_df["case_id"])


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
