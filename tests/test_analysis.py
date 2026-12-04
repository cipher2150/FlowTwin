"""Discovery, variants, conformance and insights on the sample data and on edge-case logs."""

from app.services import conformance, discovery, insights, kpis, loader, variants
from tests.conftest import DATA, tiny_log


def test_process_map_highlights_bottlenecks(p2p):
    m = discovery.process_map(p2p, "performance", 100)
    assert m["svg"].startswith("<svg")
    assert len(m["bottlenecks"]) == 3
    assert ("Match Invoice", "Approve Payment") in {(b["source"], b["target"]) for b in m["bottlenecks"]}


def test_variant_coverage_filter(p2p):
    assert discovery.process_map(p2p, "frequency", 50)["cases"] < discovery.process_map(p2p, "frequency", 100)["cases"]


def test_variants_and_rework(p2p, p2p_cases):
    table = variants.variant_table(p2p, p2p_cases)
    assert 0.55 <= table["share"].iloc[0] <= 0.66  # injected happy path share
    rework = variants.rework_table(p2p, p2p_cases)
    assert rework["activity"].iloc[0] == "Approve PO"
    assert rework["extra_days"].iloc[0] > 2


def test_slow_approver_found(p2p):
    slow = variants.slow_resources(kpis.transitions(p2p))
    assert slow.iloc[0]["resource"] == "Suresh Patel"


def test_conformance(p2p, p2p_cases):
    ref = conformance.load_reference(DATA / "reference_models" / "purchase_to_pay.json")
    fit = conformance.fitness(p2p, ref)
    assert 0.9 < fit["fitness"] < 1.0
    rules = {r["id"]: r for r in conformance.rule_violations(p2p, p2p_cases, ref)}
    assert 0.02 < rules["R2"]["share"] < 0.05  # paid without goods receipt (~3%)
    assert rules["R3"]["count"] > 0  # paid before 3-way match
    kinds = {d["kind"] for d in conformance.deviations(p2p, ref, fit["unfit_cases"])}
    assert {"Skipped step", "Unexpected step", "Repeated step"} <= kinds


def test_insights_name_the_injected_patterns(p2p, p2p_cases):
    ref = conformance.load_reference(DATA / "reference_models" / "purchase_to_pay.json")
    found = insights.generate(p2p, p2p_cases, conformance.rule_violations(p2p, p2p_cases, ref))
    text = " ".join(i["title"] + " " + i["text"] for i in found)
    for expected in ("Suresh Patel", "V-104", "East", "Approve PO", "month"):
        assert expected in text
    assert all(i["recommendation"] for i in found)


def test_single_variant_log_is_handled():
    raw = tiny_log(5)
    df, _ = loader.apply_mapping(raw, loader.guess_mapping(raw))
    cases, _ = kpis.case_table(df)
    ref = conformance.derive_reference(df)
    assert conformance.fitness(df, ref)["fitness"] == 1.0
    assert conformance.deviations(df, ref, []) == []
    assert discovery.process_map(df)["svg"]
    assert any("same path" in i["text"] for i in insights.generate(df, cases, []))
