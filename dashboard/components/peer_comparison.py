"""
Peer-Group Role Comparison Visualizations (Plotly).
"""

from typing import Dict
import plotly.graph_objects as go


def create_peer_comparison_bar_chart(
    user_counts: Dict[str, float],
    peer_medians: Dict[str, float]
) -> go.Figure:
    """
    Renders a clustered bar chart comparing an employee's activity counts against their role baseline.
    """
    metrics = [
        "Logons",
        "After-Hours",
        "USB Connects",
        "File Reads",
        "Ext Emails"
    ]
    key_mapping = {
        "Logons": "logon_count",
        "After-Hours": "after_hours_activity_count",
        "USB Connects": "usb_connect_count",
        "File Reads": "file_access_count",
        "Ext Emails": "email_external_count"
    }

    user_vals = [float(user_counts.get(key_mapping[m], 0)) for m in metrics]
    peer_vals = [float(peer_medians.get(key_mapping[m], 0)) for m in metrics]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=metrics,
        y=user_vals,
        name="Flagged User",
        marker_color="#ef4444"
    ))

    fig.add_trace(go.Bar(
        x=metrics,
        y=peer_vals,
        name="Role Peer Median",
        marker_color="#94a3b8"
    ))

    fig.update_layout(
        barmode="group",
        margin=dict(l=40, r=20, t=30, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis=dict(title="Event Count"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)"
    )
    return fig
