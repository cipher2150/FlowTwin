"""Case-level tables and KPIs, computed with SQL on an in-memory DuckDB (nothing is persisted)."""

from __future__ import annotations

import duckdb
import pandas as pd

from app.services.loader import ROLES

START, END = "▶ Start", "■ End"
DEFAULT_SLA_QUANTILE = 0.8


def sql(query: str, **tables: pd.DataFrame) -> pd.DataFrame:
    """Run a query on a throwaway in-memory DuckDB with the given DataFrames registered as tables."""
    with duckdb.connect(":memory:") as con:
        for name, table in tables.items():
            con.register(name, table)
        return con.sql(query).df()


def attribute_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Case-level attributes (constant within each case), split into (categorical, numeric)."""
    cols = [c for c in df.columns if c not in (*ROLES, "sla_days")]
    if not cols:
        return [], []
    distinct_per_case = df.groupby("case_id")[cols].nunique().max()
    constant = [c for c in cols if distinct_per_case[c] <= 1]
    numeric = [c for c in constant if pd.api.types.is_numeric_dtype(df[c])]
    categorical = [c for c in constant if c not in numeric and 1 < df[c].nunique() <= 100]
    return categorical, numeric


def case_table(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """One row per case with cycle time, rework, attributes, SLA and breach flag.

    Returns the table and a sentence explaining where the SLA came from.
    """
    categorical, numeric = attribute_columns(df)
    extra = [*categorical, *numeric] + (["sla_days"] if "sla_days" in df.columns else [])
    attrs = "".join(f', any_value("{c}") AS "{c}"' for c in extra)
    cases = sql(f"""
        SELECT case_id,
               MIN(timestamp) AS start,
               MAX(timestamp) AS "end",
               date_diff('second', MIN(timestamp), MAX(timestamp)) / 86400.0 AS cycle_days,
               COUNT(*) AS events,
               COUNT(*) - COUNT(DISTINCT activity) AS rework
               {attrs}
        FROM events GROUP BY case_id ORDER BY start
    """, events=df)
    if "sla_days" in cases.columns and cases["sla_days"].notna().any():
        cases["sla_days"] = pd.to_numeric(cases["sla_days"], errors="coerce").fillna(cases["sla_days"].median())
        note = "SLA targets come from the 'sla_days' column of your log."
    else:
        target = round(float(cases["cycle_days"].quantile(DEFAULT_SLA_QUANTILE)), 1)
        cases["sla_days"] = target
        note = (f"No SLA column found, so the target is set to {target} days "
                f"(80% of cases finish faster).")
    cases["breached"] = cases["cycle_days"] > cases["sla_days"]
    return cases, note


def overview(cases: pd.DataFrame, df: pd.DataFrame) -> dict:
    """Headline KPIs for the Overview tab."""
    row = sql("""
        SELECT COUNT(*) AS cases,
               AVG(cycle_days) AS avg_cycle,
               MEDIAN(cycle_days) AS median_cycle,
               AVG(breached::INT) AS breach_rate,
               AVG((rework > 0)::INT) AS rework_rate,
               MIN(start) AS first, MAX("end") AS last
        FROM cases
    """, cases=cases).iloc[0].to_dict()
    row["events"] = len(df)
    row["activities"] = int(df["activity"].nunique())
    row["variants"] = int(df.groupby("case_id", sort=False)["activity"].agg(tuple).nunique())
    return row


def weekly_volume(cases: pd.DataFrame) -> pd.DataFrame:
    """Cases started per week with their average cycle time."""
    return sql("""
        SELECT date_trunc('week', start) AS week, COUNT(*) AS cases, AVG(cycle_days) AS avg_cycle
        FROM cases GROUP BY 1 ORDER BY 1
    """, cases=cases)


def month_end_effect(cases: pd.DataFrame) -> pd.DataFrame:
    """Compare cases started in the last 5 days of a month with the rest."""
    return sql("""
        SELECT day(start) > day(last_day(start)) - 5 AS month_end,
               COUNT(*) AS cases, AVG(cycle_days) AS avg_cycle, AVG(breached::INT) AS breach_rate
        FROM cases GROUP BY 1
    """, cases=cases)


def segment_stats(cases: pd.DataFrame, column: str) -> pd.DataFrame:
    """Volume, cycle time and breach rate per value of a case attribute, slowest first."""
    return sql(f"""
        SELECT CAST("{column}" AS VARCHAR) AS value, COUNT(*) AS cases,
               AVG(cycle_days) AS avg_cycle, AVG(breached::INT) AS breach_rate
        FROM cases WHERE "{column}" IS NOT NULL GROUP BY 1 ORDER BY avg_cycle DESC
    """, cases=cases)


def transitions(df: pd.DataFrame) -> pd.DataFrame:
    """Every hand-off between consecutive events of a case (plus start/end), with the time it took."""
    same_case = df["case_id"].eq(df["case_id"].shift())
    steps = pd.DataFrame({
        "case_id": df["case_id"],
        "source": df["activity"].shift().where(same_case, START),
        "target": df["activity"],
        "resource": df["resource"],
        "days": (df["timestamp"].diff().dt.total_seconds() / 86400).where(same_case, 0.0),
    })
    last = df.drop_duplicates("case_id", keep="last")
    ends = pd.DataFrame({"case_id": last["case_id"], "source": last["activity"], "target": END,
                         "resource": None, "days": 0.0})
    return pd.concat([steps, ends], ignore_index=True)


def edge_stats(trans: pd.DataFrame) -> pd.DataFrame:
    """Directly-follows graph: count and duration statistics per (source, target) pair."""
    return sql("""
        SELECT source, target, COUNT(*) AS count, COUNT(DISTINCT case_id) AS cases,
               AVG(days) AS mean_days, MEDIAN(days) AS median_days, SUM(days) AS total_days
        FROM trans GROUP BY 1, 2 ORDER BY total_days DESC
    """, trans=trans)
