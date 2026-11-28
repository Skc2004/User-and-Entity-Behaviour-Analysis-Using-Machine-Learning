"""
Forensic Event Timeline and Explainability Drilldown Component.
"""

from typing import Any, Dict, List
import pandas as pd


def format_evidence_html(evidence: Dict[str, Any]) -> str:
    """
    Formats the forensic evidence package into styled HTML alert cards.
    """
    cards = []

    # Time evidence card
    time_info = evidence.get("time_anomaly")
    if time_info:
        cards.append(f"""
        <div style="background-color: #fef2f2; border-left: 4px solid #ef4444; padding: 12px; margin-bottom: 10px; border-radius: 4px;">
            <strong style="color: #991b1b;">⏰ Temporal Anomaly Detected:</strong><br>
            <span style="font-size: 13px; color: #374151;">
                Outlier <b>{time_info.get('activity')}</b> occurred at <b>{time_info.get('timestamp')}</b> on <b>{time_info.get('workstation')}</b>.<br>
                Classified as <i>{'Off-Hours / Weekend' if time_info.get('is_after_hours') else 'Workday Anomaly'}</i>.
            </span>
        </div>
        """)

    # Volumetric spike card
    spikes = evidence.get("volumetric_spikes")
    if spikes:
        items = "".join([f"<li><b>{s['channel']}</b>: {s['contribution_share']*100:.1f}% share of volumetric excess</li>" for s in spikes])
        cards.append(f"""
        <div style="background-color: #fffbeb; border-left: 4px solid #f59e0b; padding: 12px; margin-bottom: 10px; border-radius: 4px;">
            <strong style="color: #92400e;">📊 Volumetric Spike Detected:</strong><br>
            <ul style="margin: 4px 0 0 16px; font-size: 13px; color: #374151;">
                {items}
            </ul>
        </div>
        """)

    # Sequential anomaly card
    seq_info = evidence.get("sequential_anomaly")
    if seq_info:
        cards.append(f"""
        <div style="background-color: #f5f3ff; border-left: 4px solid #8b5cf6; padding: 12px; margin-bottom: 10px; border-radius: 4px;">
            <strong style="color: #5b21b6;">🔀 Contextual Sequence Anomaly:</strong><br>
            <span style="font-size: 13px; color: #374151;">
                {seq_info}
            </span>
        </div>
        """)

    return "".join(cards) if cards else "<p style='color: #6b7280;'>No anomalous evidence records flagged.</p>"
