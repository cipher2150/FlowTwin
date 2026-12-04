"""Plotly figures built on the server in one consistent theme; the browser only renders the JSON."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

TEAL, TEAL_LIGHT, SLATE, RED, AMBER, GREEN = "#0f766e", "#5eead4", "#94a3b8", "#dc2626", "#d97706", "#16a34a"
FONT = "Inter, system-ui, sans-serif"

pio.templates["flowtwin"] = go.layout.Template(layout=go.Layout(
    font={"family": FONT, "size": 12, "color": "#334155"},
    colorway=[TEAL, SLATE, TEAL_LIGHT, "#334155", AMBER],
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    margin={"l": 48, "r": 16, "t": 16, "b": 40},
    xaxis={"gridcolor": "#f1f5f9", "linecolor": "#e2e8f0", "zeroline": False},
    yaxis={"gridcolor": "#f1f5f9", "linecolor": "#e2e8f0", "zeroline": False},
    legend={"orientation": "h", "y": -0.18, "x": 0},
    hoverlabel={"font": {"family": FONT}},
))


def to_json(fig: go.Figure) -> str:
    fig.update_layout(template="flowtwin")
    return fig.to_json()


def cases_over_time(weekly: pd.DataFrame) -> str:
    fig = go.Figure([
        go.Bar(x=weekly["week"], y=weekly["cases"], name="Cases started", marker_color=TEAL,
               hovertemplate="Week of %{x|%d %b %Y}: %{y} cases<extra></extra>"),
        go.Scatter(x=weekly["week"], y=weekly["avg_cycle"], name="Avg cycle time (days)", yaxis="y2",
                   line={"color": AMBER, "width": 2}, hovertemplate="%{y:.1f} days<extra></extra>"),
    ])
    fig.update_layout(yaxis={"title": "Cases per week"}, yaxis2={"title": "Days", "overlaying": "y", "side": "right",
                                                                 "showgrid": False}, bargap=0.25)
    return to_json(fig)


def horizontal_bars(labels: list[str], values: list[float], unit: str, highlight: int = 0) -> str:
    """Ranked bar chart, biggest on top; the first `highlight` bars are red."""
    colors = [RED if i < highlight else TEAL for i in range(len(values))]
    fig = go.Figure(go.Bar(y=labels[::-1], x=values[::-1], orientation="h", marker_color=colors[::-1],
                           hovertemplate=f"%{{y}}: %{{x:.1f}} {unit}<extra></extra>"))
    fig.update_layout(xaxis={"title": unit}, margin={"l": 8}, height=max(260, 28 * len(values) + 60))
    fig.update_yaxes(automargin=True)
    return to_json(fig)


def gauge(value: float) -> str:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value * 100, number={"suffix": "%", "font": {"size": 40}},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": TEAL},
               "steps": [{"range": [0, 70], "color": "#fee2e2"}, {"range": [70, 90], "color": "#fef3c7"},
                         {"range": [90, 100], "color": "#dcfce7"}]}))
    fig.update_layout(height=220, margin={"l": 24, "r": 24, "t": 16, "b": 0})
    return to_json(fig)


def utilisation(base: dict, scen: dict) -> str:
    acts = sorted(base, key=base.get, reverse=True)
    fig = go.Figure([
        go.Bar(x=acts, y=[base[a] * 100 for a in acts], name="Baseline", marker_color=SLATE),
        go.Bar(x=acts, y=[scen[a] * 100 for a in acts], name="Scenario", marker_color=TEAL),
    ])
    fig.add_hline(y=100, line_dash="dot", line_color=RED)
    fig.update_layout(barmode="group", yaxis={"title": "Utilisation %"}, height=320, xaxis={"tickangle": -30})
    return to_json(fig)
