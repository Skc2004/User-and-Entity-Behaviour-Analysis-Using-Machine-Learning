"""
Unit and smoke tests for Phase 9: SOC Dashboard Components and Visualization Pipeline.
"""

import unittest
import plotly.graph_objects as go

from dashboard.app import load_demonstration_alerts
from dashboard.components.log_drilldown import format_evidence_html
from dashboard.components.peer_comparison import create_peer_comparison_bar_chart
from dashboard.components.radar_chart import (
    create_attribution_donut_chart,
    create_risk_radar_chart,
)


class TestDashboardComponents(unittest.TestCase):
    def test_risk_radar_chart_generation(self):
        severities = {"time": 0.85, "count": 0.65, "pattern": 0.40}
        fig = create_risk_radar_chart(severities, peer_deviation_ratio=0.7, entity_novelty_iuf=0.5)

        self.assertIsInstance(fig, go.Figure)
        self.assertEqual(len(fig.data), 2, "Radar chart should have anomaly vector and baseline limit traces.")
        self.assertEqual(fig.data[0].type, "scatterpolar")

    def test_attribution_donut_chart_generation(self):
        weights = {"time": 0.50, "count": 0.35, "pattern": 0.15}
        fig = create_attribution_donut_chart(weights)

        self.assertIsInstance(fig, go.Figure)
        self.assertEqual(len(fig.data), 1)
        self.assertEqual(fig.data[0].type, "pie")

    def test_peer_comparison_bar_chart(self):
        user_c = {"logon_count": 5, "after_hours_activity_count": 2, "usb_connect_count": 10, "file_access_count": 200, "email_external_count": 50}
        peer_m = {"logon_count": 2, "after_hours_activity_count": 0, "usb_connect_count": 0, "file_access_count": 15, "email_external_count": 1}
        fig = create_peer_comparison_bar_chart(user_c, peer_m)

        self.assertIsInstance(fig, go.Figure)
        self.assertEqual(len(fig.data), 2, "Should contain User bar and Peer Median bar.")

    def test_evidence_html_formatting(self):
        evidence = {
            "time_anomaly": {
                "timestamp": "2010-12-01 02:45:00",
                "activity": "Logon",
                "workstation": "PC-FINANCE-01",
                "is_after_hours": True
            },
            "volumetric_spikes": [{"channel": "USB Connects", "contribution_share": 0.85}],
            "sequential_anomaly": "Unusual transition on novel machine"
        }
        html_str = format_evidence_html(evidence)
        self.assertIn("Temporal Anomaly Detected", html_str)
        self.assertIn("PC-FINANCE-01", html_str)
        self.assertIn("Volumetric Spike Detected", html_str)
        self.assertIn("Contextual Sequence Anomaly", html_str)

    def test_dashboard_alert_loading_and_ranking(self):
        df_alerts = load_demonstration_alerts()
        self.assertEqual(len(df_alerts), 250)
        self.assertIn("Unified Risk", df_alerts.columns)
        self.assertIn("Rank", df_alerts.columns)
        # Check sorted descending
        self.assertGreaterEqual(df_alerts.iloc[0]["Unified Risk"], df_alerts.iloc[-1]["Unified Risk"])


if __name__ == "__main__":
    unittest.main()
