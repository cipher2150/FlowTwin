"""Variants, waiting time per hand-off, rework loops and resource performance."""

from __future__ import annotations

import pandas as pd

from app.services.kpis import END, START, sql

ARROW = " → "


def case_variants(df: pd.DataFrame) -> pd.Series:
    """case_id -> tuple of activities in order (the case's variant)."""
    return df.groupby("case_id", sort=False)["activity"].agg(tuple)


def variant_table(df: pd.DataFrame, cases: pd.DataFrame) -> pd.DataFrame:
    """Variants by frequency with share of cases and average cycle time."""
    v = case_variants(df).rename("variant").reset_index()
    v = v.merge(cases[["case_id", "cycle_days", "breached"]], on="case_id")
    table = (v.groupby("variant", sort=False)
              .agg(cases=("case_id", "size"), avg_cycle=("cycle_days", "mean"), breach_rate=("breached", "mean"))
              .sort_values("cases", ascending=False).reset_index())
    table["share"] = table["cases"] / len(v)
    table["steps"] = table["variant"].map(len)
    table["label"] = table["variant"].map(ARROW.join)
    return table


def top_variant_cases(df: pd.DataFrame, coverage_pct: float) -> pd.DataFrame:
    """Keep only cases of the most frequent variants that together cover coverage_pct% of cases."""
    if coverage_pct >= 100:
        return df
    variants = case_variants(df)
    counts = variants.value_counts()
    cumulative = counts.cumsum() / counts.sum()
    keep = set(counts.index[: int((cumulative < coverage_pct / 100).sum()) + 1])
    return df[df["case_id"].isin(variants.index[variants.map(keep.__contains__)])]


def waiting_table(edges: pd.DataFrame) -> pd.DataFrame:
    """Hand-offs ranked by total waiting time, with their share of all process time."""
    real = edges[(edges["source"] != START) & (edges["target"] != END)].copy()
    real["time_share"] = real["total_days"] / real["total_days"].sum() if real["total_days"].sum() else 0.0
    return real.sort_values("total_days", ascending=False).reset_index(drop=True)


def rework_table(df: pd.DataFrame, cases: pd.DataFrame) -> pd.DataFrame:
    """Activities that repeat within a case: cases affected and the extra cycle time they carry."""
    counts = df.groupby(["case_id", "activity"]).size()
    repeated = counts[counts > 1].reset_index()[["case_id", "activity"]]
    if repeated.empty:
        return pd.DataFrame(columns=["activity", "cases", "share", "extra_days"])
    clean_avg = cases.loc[cases["rework"] == 0, "cycle_days"].mean()
    merged = repeated.merge(cases[["case_id", "cycle_days"]], on="case_id")
    table = merged.groupby("activity").agg(cases=("case_id", "size"), avg_cycle=("cycle_days", "mean")).reset_index()
    table["share"] = table["cases"] / len(cases)
    table["extra_days"] = table["avg_cycle"] - (clean_avg if pd.notna(clean_avg) else table["avg_cycle"])
    return table.sort_values("cases", ascending=False).reset_index(drop=True)


def resource_table(trans: pd.DataFrame) -> pd.DataFrame:
    """Per resource: events handled, main activity and average time from hand-off to completion."""
    work = trans[(trans["source"] != START) & (trans["target"] != END)]
    return sql("""
        SELECT resource, COUNT(*) AS events, mode(target) AS main_activity, AVG(days) AS avg_days
        FROM work GROUP BY 1 ORDER BY avg_days DESC
    """, work=work)


def slow_resources(trans: pd.DataFrame, min_events: int = 30) -> pd.DataFrame:
    """(activity, resource) pairs compared with colleagues doing the same activity, slowest ratio first."""
    work = trans[(trans["source"] != START) & (trans["target"] != END) & (trans["resource"] != "Unknown")]
    return sql(f"""
        WITH per AS (
            SELECT target AS activity, resource, COUNT(*) AS events, AVG(days) AS avg_days, SUM(days) AS total_days
            FROM work GROUP BY 1, 2
        ), tot AS (
            SELECT activity, SUM(events) AS events, SUM(total_days) AS total_days, COUNT(*) AS people
            FROM per GROUP BY 1
        )
        SELECT per.activity, per.resource, per.events, per.avg_days,
               (tot.total_days - per.total_days) / (tot.events - per.events) AS others_days
        FROM per JOIN tot USING (activity)
        WHERE tot.people > 1 AND per.events >= {int(min_events)} AND tot.events > per.events
        ORDER BY per.avg_days / NULLIF(others_days, 0) DESC
    """, work=work)
