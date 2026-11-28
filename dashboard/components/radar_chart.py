"""
Multi-Modal Risk Radar and Breakdown Visualizations (Plotly).
"""

from typing import Dict
import plotly.graph_objects as go


def create_risk_radar_chart(
    calibrated_severities: Dict[str, float],
    peer_deviation_ratio: float = 0.5,
    entity_novelty_iuf: float = 0.5
) -> go.Figure:
    """
    Renders an interactive 5-axis spider/radar chart displaying the multi-modal anomaly profile.
    
    Axes:
    1. Temporal Deviation (von Mises KDE)
    2. Volumetric Surge (Robust MAD)
    3. Sequential Syntax (Action Transformer)
    4. Peer-Group Divergence
    5. Entity Novelty (IUF)
    """
    categories = [
        "Temporal (Time)",
        "Volumetric (Count)",
        "Sequential (Pattern)",
        "Peer Divergence",
        "Entity Novelty"
    ]

    values = [
        min(1.0, max(0.0, calibrated_severities.get("time", 0.0))),
        min(1.0, max(0.0, calibrated_severities.get("count", 0.0))),
        min(1.0, max(0.0, calibrated_severities.get("pattern", 0.0))),
        min(1.0, max(0.0, peer_deviation_ratio)),
        min(1.0, max(0.0, entity_novelty_iuf))
    ]
    # Close the radar polygon by repeating the first coordinate
    categories.append(categories[0])
    values.append(values[0])

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=categories,
        fill="toself",
        fillcolor="rgba(239, 68, 68, 0.25)",
        line=dict(color="#ef4444", width=2.5),
        name="Anomaly Vector"
    ))

    # Add nominal baseline reference boundary at 0.35
    baseline_nominal = [0.35] * len(categories)
    fig.add_trace(go.Scatterpolar(
        r=baseline_nominal,
        theta=categories,
        line=dict(color="#10b981", width=1.5, dash="dash"),
        name="Nominal Baseline Limit"
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1.0],
                tickfont=dict(size=10)
            )
        ),
        margin=dict(l=40, r=40, t=30, b=30),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, xanchor="center", x=0.5),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    return fig


def create_attribution_donut_chart(attribution_weights: Dict[str, float]) -> go.Figure:
    """
    Renders an attribution donut chart showing relative percentage contribution of each engine.
    """
    labels = ["Time Engine", "Count Engine", "Pattern Engine"]
    values = [
        attribution_weights.get("time", 0.333),
        attribution_weights.get("count", 0.333),
        attribution_weights.get("pattern", 0.334)
    ]
    colors = ["#3b82f6", "#f59e0b", "#8b5cf6"]

    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.55,
        marker=dict(colors=colors),
        textinfo="label+percent",
        hoverinfo="label+value+percent"
    )])

    fig.update_layout(
        margin=dict(l=20, r=20, t=20, b=20),
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)"
    )
    return fig
