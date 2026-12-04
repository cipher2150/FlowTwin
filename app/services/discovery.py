"""Process discovery: directly-follows graph rendered to SVG with Graphviz."""

from __future__ import annotations

import graphviz
import pandas as pd

from app.services.insights import fmt_days
from app.services.kpis import END, START, edge_stats, transitions
from app.services.variants import top_variant_cases

ACCENT, ACCENT_LIGHT, RED, SLATE = "#0f766e", "#ccfbf1", "#dc2626", "#94a3b8"
N_BOTTLENECKS = 3


def process_map(df: pd.DataFrame, mode: str = "frequency", coverage_pct: float = 100) -> dict:
    """Build the process map for the most frequent variants covering coverage_pct% of cases.

    mode="frequency" labels edges with case counts; mode="performance" with average duration.
    The N edges with the largest total waiting time are drawn in red.
    """
    sub = top_variant_cases(df, coverage_pct)
    edges = edge_stats(transitions(sub))
    activity_counts = sub["activity"].value_counts()
    real = edges[(edges["source"] != START) & (edges["target"] != END)]
    bottlenecks = real.nlargest(N_BOTTLENECKS, "total_days")
    hot = set(zip(bottlenecks["source"], bottlenecks["target"], strict=True))

    g = graphviz.Digraph(graph_attr={"rankdir": "TB", "bgcolor": "transparent", "nodesep": "0.35",
                                     "ranksep": "0.4", "fontname": "Inter, Helvetica, Arial"},
                         node_attr={"shape": "box", "style": "rounded,filled", "fontname": "Inter, Helvetica, Arial",
                                    "fontsize": "11", "color": ACCENT, "penwidth": "1.2", "margin": "0.18,0.08"},
                         edge_attr={"fontname": "Inter, Helvetica, Arial", "fontsize": "9", "arrowsize": "0.6"})
    ids = {name: f"n{i}" for i, name in enumerate([START, END, *activity_counts.index])}
    g.node(ids[START], "", shape="circle", width="0.22", style="filled", fillcolor=ACCENT, color=ACCENT)
    g.node(ids[END], "", shape="doublecircle", width="0.18", style="filled", fillcolor="#334155", color="#334155")
    top = activity_counts.max()
    for name, count in activity_counts.items():
        strong = count / top > 0.5
        g.node(ids[name], f"{name}\n{count:,}", fillcolor=ACCENT if strong else ACCENT_LIGHT,
               fontcolor="white" if strong else "#134e4a")

    max_count = edges["count"].max()
    for e in edges.itertuples():
        is_hot = (e.source, e.target) in hot
        boundary = e.source == START or e.target == END
        label = "" if boundary else (f"{e.count:,}" if mode == "frequency" else fmt_days(e.mean_days))
        g.edge(ids[e.source], ids[e.target], label=f" {label} ",
               penwidth=f"{0.8 + 4.5 * e.count / max_count:.2f}",
               color=RED if is_hot else SLATE, fontcolor=RED if is_hot else "#475569",
               style="dashed" if boundary else "solid")
    svg = g.pipe(format="svg").decode("utf-8")
    return {
        "svg": svg[svg.find("<svg"):],
        "cases": int(sub["case_id"].nunique()),
        "total_cases": int(df["case_id"].nunique()),
        "bottlenecks": bottlenecks.to_dict("records"),
    }
