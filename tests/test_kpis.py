from app.services import kpis, loader
from tests.conftest import tiny_log


def test_case_table(p2p, p2p_cases):
    assert len(p2p_cases) == 2000
    assert p2p_cases["cycle_days"].min() >= 0
    assert 0.18 < p2p_cases["breached"].mean() < 0.28  # injected breach rate ~20-25%
    assert set(kpis.attribute_columns(p2p)[0]) == {"department", "vendor", "region"}


def test_overview(p2p, p2p_cases):
    k = kpis.overview(p2p_cases, p2p)
    assert k["cases"] == 2000
    assert k["avg_cycle"] > k["median_cycle"] > 0
    assert 0.1 < k["rework_rate"] < 0.25
    assert k["variants"] > 20


def test_sla_fallback_without_column():
    df, _ = loader.apply_mapping(tiny_log(10), loader.guess_mapping(tiny_log(10)))
    cases, note = kpis.case_table(df)
    assert "No SLA column" in note
    assert cases["sla_days"].nunique() == 1


def test_transitions_cover_every_event(p2p):
    trans = kpis.transitions(p2p)
    assert len(trans) == len(p2p) + p2p["case_id"].nunique()
    assert (trans["days"] >= 0).all()


def test_month_end_spike(p2p_cases):
    stats = kpis.month_end_effect(p2p_cases).set_index("month_end")
    assert stats.loc[True, "avg_cycle"] > stats.loc[False, "avg_cycle"]
