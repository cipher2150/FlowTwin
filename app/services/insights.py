"""Turn analysis results into ranked, plain-English insights with recommendations."""

from __future__ import annotations

import math

import pandas as pd

from app.services import kpis, variants

MIN_SEGMENT_CASES = 10
SLOW_FACTOR = 1.15  # a segment is "slow" when its average cycle time is 15%+ above the overall average


# ---------------------------------------------------------------- formatting (also used as Jinja filters)
def fmt_days(days: float | None) -> str:
    """Human duration: '35 min', '6.5 h', '4.2 days'."""
    if days is None or (isinstance(days, float) and math.isnan(days)):
        return "–"
    if days < 1 / 24:
        return f"{days * 1440:.0f} min"
    if days < 1:
        return f"{days * 24:.1f} h"
    return f"{days:.1f} days"


def fmt_inr(value: float | None) -> str:
    """Indian-style money: ₹8,500 / ₹6.2L / ₹1.4Cr."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    if abs(value) >= 1e7:
        return f"₹{value / 1e7:.1f}Cr"
    if abs(value) >= 1e5:
        return f"₹{value / 1e5:.1f}L"
    return f"₹{value:,.0f}"


def fmt_pct(share: float | None, digits: int = 0) -> str:
    if share is None or (isinstance(share, float) and math.isnan(share)):
        return "–"
    return f"{share * 100:.{digits}f}%"


def fmt_value(column: str, value: float) -> str:
    """Format a numeric case attribute: money-like columns in ₹, others as plain numbers."""
    return fmt_inr(value) if any(k in column for k in ("value", "amount", "cost", "price")) else f"{value:,.0f}"


def _insight(kind: str, title: str, text: str, score: float, severity: str, recommendation: str) -> dict:
    return {"kind": kind, "title": title, "text": text, "score": score, "severity": severity,
            "recommendation": recommendation}


def _names(values: list[str]) -> str:
    return values[0] if len(values) == 1 else ", ".join(values[:-1]) + " and " + values[-1]


# ---------------------------------------------------------------- individual insights
def bottleneck(edges: pd.DataFrame, total_days: float) -> dict | None:
    waits = variants.waiting_table(edges)
    if waits.empty or not total_days:
        return None
    w = waits.iloc[0]
    share = w.total_days / total_days
    return _insight(
        "bottleneck", "Biggest bottleneck",
        f"The hand-off from '{w.source}' to '{w.target}' takes {fmt_days(w.mean_days)} on average across "
        f"{w.cases:,} cases, which is {fmt_pct(share)} of all process time.",
        share, "warning" if share > 0.1 else "info",
        f"Find out why work waits before '{w.target}' (capacity, batching or external lead times) and set a target for it.")


def slow_resource(trans: pd.DataFrame, total_days: float) -> dict | None:
    slow = variants.slow_resources(trans)
    if slow.empty or not total_days:
        return None
    s = slow.iloc[0]
    if not s.others_days or s.avg_days / s.others_days < 1.5:
        return None
    lost = s.events * (s.avg_days - s.others_days)
    return _insight(
        "resource", f"Workload hotspot: {s.resource}",
        f"{s.resource} takes {fmt_days(s.avg_days)} on average for '{s.activity}', compared with "
        f"{fmt_days(s.others_days)} for colleagues. That adds {lost:,.0f} case-days of waiting across {s.events:,} cases.",
        lost / total_days, "warning",
        f"Rebalance '{s.activity}' work away from {s.resource} or add a delegate with the same authority.")


def rework(df: pd.DataFrame, cases: pd.DataFrame, total_days: float) -> dict | None:
    table = variants.rework_table(df, cases)
    if table.empty or not total_days:
        return None
    r = table.iloc[0]
    extra = max(r.extra_days, 0)
    return _insight(
        "rework", "Rework loops",
        f"'{r.activity}' is repeated in {fmt_pct(r.share)} of cases ({r.cases:,}). Those cases take "
        f"{fmt_days(extra)} longer than cases without rework, about {r.cases * extra:,.0f} case-days in total.",
        r.cases * extra / total_days, "warning" if r.share > 0.05 else "info",
        f"Find out why '{r.activity}' has to be redone (wrong prices, quantities or data) and fix it at the source.")


def slow_segments(cases: pd.DataFrame, columns: list[str], total_days: float) -> list[dict]:
    out = []
    avg = cases["cycle_days"].mean()
    for col in columns:
        stats = kpis.segment_stats(cases, col)
        slow = stats[(stats["cases"] >= max(MIN_SEGMENT_CASES, 0.02 * len(cases)))
                     & (stats["avg_cycle"] > SLOW_FACTOR * avg)].head(2)
        if slow.empty or len(stats) < 2:
            continue
        n = int(slow["cases"].sum())
        seg_cycle = (slow["cases"] * slow["avg_cycle"]).sum() / n
        breach = (slow["cases"] * slow["breach_rate"]).sum() / n
        label = col.replace("_", " ")
        names = _names(list(slow["value"]))
        plural = len(slow) > 1
        out.append(_insight(
            "segment", f"Slow {label}{'s' if plural else ''}: {names}",
            f"Cases for {label}{'s' if plural else ''} {names} take {fmt_days(seg_cycle - avg)} longer than average "
            f"({fmt_days(seg_cycle)} vs {fmt_days(avg)}) and breach SLA {fmt_pct(breach)} of the time ({n:,} cases).",
            n * (seg_cycle - avg) / total_days, "warning",
            f"Review terms, capacity and hand-offs for {label} {names}, or move volume to faster alternatives."))
    return out


def high_value(cases: pd.DataFrame, columns: list[str], total_days: float) -> list[dict]:
    out = []
    for col in columns:
        values = pd.to_numeric(cases[col], errors="coerce")
        if values.nunique() < 10:
            continue
        cut = values.quantile(0.9)
        top, rest = cases[values > cut], cases[values <= cut]
        if len(top) < MIN_SEGMENT_CASES or top["cycle_days"].mean() < SLOW_FACTOR * rest["cycle_days"].mean():
            continue
        extra = top["cycle_days"].mean() - rest["cycle_days"].mean()
        label = col.replace("_", " ")
        out.append(_insight(
            "value", f"High {label} cases are slower",
            f"Cases with {label} above {fmt_value(col, cut)} (top 10%) take {fmt_days(extra)} longer and breach SLA "
            f"{fmt_pct(top['breached'].mean())} of the time, vs {fmt_pct(rest['breached'].mean())} for the rest.",
            len(top) * extra / total_days, "warning",
            "Run extra approvals for high-value cases in parallel and give them their own SLA and owner."))
    return out


def compliance(violations: list[dict], cases: pd.DataFrame) -> dict | None:
    broken = [v for v in violations if v["count"]]
    if not broken:
        return None
    ids = set().union(*(v["all_case_ids"] for v in broken))
    worst = max(broken, key=lambda v: v["count"])
    share = len(ids) / len(cases)
    money = ""
    if "order_value" in cases.columns:
        spend = cases.loc[cases["case_id"].isin(worst["all_case_ids"]), "order_value"].sum()
        money = f", covering {fmt_inr(spend)} of spend"
    return _insight(
        "compliance", "Rule violations",
        f"{len(ids):,} cases ({fmt_pct(share, 1)}) break at least one business rule. The most common is "
        f"'{worst['description']}': {worst['count']:,} cases{money}.",
        2 * share, "risk",
        "Enforce the rule in the system (for example, block payment until goods receipt and invoice match are recorded).")


def month_end(cases: pd.DataFrame, total_days: float) -> dict | None:
    stats = kpis.month_end_effect(cases).set_index("month_end")
    if len(stats) < 2 or stats.loc[True, "cases"] < MIN_SEGMENT_CASES:
        return None
    peak, normal = stats.loc[True], stats.loc[False]
    lift = peak.avg_cycle / normal.avg_cycle - 1
    if lift < 0.1:
        return None
    return _insight(
        "seasonality", "Month-end crunch",
        f"Cases started in the last 5 days of a month make up {fmt_pct(peak.cases / len(cases))} of volume and take "
        f"{fmt_pct(lift)} longer ({fmt_days(peak.avg_cycle)} vs {fmt_days(normal.avg_cycle)}).",
        peak.cases * (peak.avg_cycle - normal.avg_cycle) / total_days, "info",
        "Smooth month-end peaks with earlier cut-offs, or plan temporary approval capacity for the last week.")


def sla_summary(cases: pd.DataFrame) -> dict | None:
    late = cases[cases["breached"]]
    if late.empty:
        return None
    overrun = (late["cycle_days"] - late["sla_days"]).mean()
    share = len(late) / len(cases)
    return _insight(
        "sla", "SLA breaches",
        f"{fmt_pct(share)} of cases ({len(late):,}) missed their SLA. Late cases finished "
        f"{fmt_days(overrun)} after the deadline on average.",
        share, "risk" if share > 0.15 else "warning",
        "Track cases against their SLA daily and escalate those still open close to the deadline.")


def happy_path(vtable: pd.DataFrame) -> dict | None:
    if vtable.empty:
        return None
    top = vtable.iloc[0]
    if len(vtable) == 1:
        text = "Every case follows the same path. The process is fully standardised."
    else:
        others = vtable.iloc[1:]
        other_cycle = (others["cases"] * others["avg_cycle"]).sum() / others["cases"].sum()
        text = (f"{fmt_pct(top.share)} of cases follow the most common path ({fmt_days(top.avg_cycle)} on average). "
                f"The other {fmt_pct(1 - top.share)} spread over {len(others):,} variants and average "
                f"{fmt_days(other_cycle)}.")
    return _insight("variants", "Process standardisation", text, 0.01, "info",
                    "Standardise the most common exceptions into documented paths, and remove the rest.")


def generate(df: pd.DataFrame, cases: pd.DataFrame, violations: list[dict]) -> list[dict]:
    """All insights for a log, ranked by impact (share of total case-days lost; compliance weighted up)."""
    trans = kpis.transitions(df)
    edges = kpis.edge_stats(trans)
    total_days = float(cases["cycle_days"].sum())
    categorical, numeric = kpis.attribute_columns(df)
    found = [bottleneck(edges, total_days), slow_resource(trans, total_days), rework(df, cases, total_days),
             *slow_segments(cases, categorical, total_days), *high_value(cases, numeric, total_days),
             compliance(violations, cases), month_end(cases, total_days), sla_summary(cases),
             happy_path(variants.variant_table(df, cases))]
    return sorted((i for i in found if i), key=lambda i: i["score"], reverse=True)
