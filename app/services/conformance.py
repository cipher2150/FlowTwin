"""Conformance checking: token-based replay against a reference model, deviations and business rules."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import pm4py
from pm4py.objects.log.obj import Event, EventLog, Trace

from app.services.variants import case_variants

log = logging.getLogger(__name__)
MAX_CASE_IDS = 50  # case ids listed per deviation in the UI


def load_reference(path: Path) -> dict | None:
    """Read a reference model JSON (happy path, allowed paths, business rules), or None if absent."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def derive_reference(df: pd.DataFrame) -> dict:
    """Without a reference model, treat the most common variant as the ideal path (no rules)."""
    happy = list(case_variants(df).value_counts().index[0])
    return {"name": "Most common path (auto-detected)", "happy_path": happy, "allowed_paths": [happy],
            "rules": [], "derived": True}


def reference_net(ref: dict) -> tuple:
    """Discover a Petri net from the allowed paths with the Inductive Miner."""
    rows = [{"case:concept:name": str(i), "concept:name": act,
             "time:timestamp": pd.Timestamp("2024-01-01") + pd.Timedelta(minutes=j)}
            for i, path in enumerate(ref["allowed_paths"]) for j, act in enumerate(path)]
    return pm4py.discover_petri_net_inductive(pd.DataFrame(rows))


def fitness(df: pd.DataFrame, ref: dict) -> dict:
    """Token-based replay of each distinct variant, weighted by its number of cases.

    Log fitness follows the standard formula 0.5*(1 - missing/consumed) + 0.5*(1 - remaining/produced).
    """
    net, im, fm = reference_net(ref)
    variants = case_variants(df)
    counts = variants.value_counts()
    event_log = EventLog([Trace([Event({"concept:name": a}) for a in v], attributes={"concept:name": str(i)})
                          for i, v in enumerate(counts.index)])
    diag = pm4py.conformance_diagnostics_token_based_replay(event_log, net, im, fm)
    w = counts.to_numpy()
    tot = {k: sum(d[k] * n for d, n in zip(diag, w, strict=True))
           for k in ("missing_tokens", "consumed_tokens", "remaining_tokens", "produced_tokens")}
    log_fitness = (0.5 * (1 - tot["missing_tokens"] / max(tot["consumed_tokens"], 1))
                   + 0.5 * (1 - tot["remaining_tokens"] / max(tot["produced_tokens"], 1)))
    fit_variant = dict(zip(counts.index, (d["trace_is_fit"] for d in diag), strict=True))
    unfit = variants.index[~variants.map(fit_variant.__getitem__).astype(bool)]
    return {"fitness": float(log_fitness), "fit_share": float(1 - len(unfit) / len(variants)),
            "unfit_cases": list(unfit)}


def _first_positions(df: pd.DataFrame, activities: set[str]) -> pd.DataFrame:
    """Case x activity table with the position of each activity's first occurrence (NaN if absent)."""
    pos = df.assign(pos=df.groupby("case_id").cumcount())
    pos = pos[pos["activity"].isin(activities)].groupby(["case_id", "activity"])["pos"].min().unstack()
    return pos.reindex(index=df["case_id"].unique(), columns=sorted(activities))


def rule_violations(df: pd.DataFrame, cases: pd.DataFrame, ref: dict) -> list[dict]:
    """Check each business rule; return one result per rule with the violating cases."""
    rules = ref.get("rules", [])
    acts = {r[k] for r in rules for k in ("activity", "first", "then") if k in r}
    if not rules:
        return []
    pos = _first_positions(df, acts)
    value = cases.set_index("case_id")["order_value"] if "order_value" in cases.columns else None
    results = []
    for rule in rules:
        if rule["type"] == "mandatory":
            bad = pos[rule["activity"]].isna()
        elif rule["type"] == "precedence":
            first, then = pos[rule["first"]], pos[rule["then"]]
            bad = then.notna() & (first.isna() | (first > then))
        elif rule["type"] == "value_approval" and value is not None:
            bad = (value.reindex(pos.index) > rule["min_order_value"]) & pos[rule["activity"]].isna()
        else:
            log.warning("Skipping unsupported rule %s", rule)
            continue
        ids = list(pos.index[bad])
        results.append({**rule, "count": len(ids), "share": len(ids) / len(pos), "case_ids": ids[:MAX_CASE_IDS],
                        "all_case_ids": ids})
    return results


def deviations(df: pd.DataFrame, ref: dict, unfit_cases: list[str]) -> list[dict]:
    """Deviation types vs the reference: skipped steps, unexpected steps, repeats, other order issues."""
    n_cases = df["case_id"].nunique()
    counts = df.groupby(["case_id", "activity"]).size()
    present = counts.reset_index()[["case_id", "activity"]]
    allowed = set().union(*map(set, ref["allowed_paths"]))
    required = set.intersection(*map(set, ref["allowed_paths"]))
    all_cases = pd.Index(df["case_id"].unique())
    found: list[dict] = []

    def add(kind: str, activity: str, ids: pd.Index | list) -> None:
        ids = list(ids)
        if ids:
            found.append({"kind": kind, "activity": activity, "count": len(ids), "share": len(ids) / n_cases,
                          "case_ids": ids[:MAX_CASE_IDS], "all_case_ids": ids})

    for act in sorted(required):
        add("Skipped step", act, all_cases.difference(present.loc[present["activity"] == act, "case_id"]))
    for act in sorted(set(present["activity"]) - allowed):
        add("Unexpected step", act, present.loc[present["activity"] == act, "case_id"])
    repeats = counts[counts > 1].reset_index()
    for act, group in repeats.groupby("activity"):
        add("Repeated step", act, group["case_id"])
    explained = set().union(*(d["all_case_ids"] for d in found)) if found else set()
    # Unfit cases not explained above have their steps in the wrong order.
    add("Steps out of order", "", [c for c in unfit_cases if c not in explained])
    return sorted(found, key=lambda d: d["count"], reverse=True)
