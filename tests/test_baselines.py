"""
Unit tests for Phase 3: RuleEngineBaseline, IsolationForestBaseline, AutoencoderBaseline, and DeepLogLstmBaseline.
"""

from datetime import datetime
import unittest
import numpy as np
import pandas as pd

from src.baselines.autoencoder import AutoencoderBaseline
from src.baselines.deeplog_lstm import DeepLogLstmBaseline
from src.baselines.isolation_forest import IsolationForestBaseline, NUMERICAL_FEATURE_COLS
from src.baselines.rule_engine import RuleEngineBaseline
from src.features.sessionizer import UserSession


class TestBaselines(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        n_samples = 50
        # Generate representative normal baseline data
        data = {col: np.random.poisson(lam=2.0, size=n_samples) for col in NUMERICAL_FEATURE_COLS}
        data["user_id"] = [f"USER_{i%5}" for i in range(n_samples)]
        data["date"] = [datetime(2010, 5, 1).date() for _ in range(n_samples)]
        self.train_df = pd.DataFrame(data)

        # Normal test sample
        self.normal_row = pd.DataFrame([{col: 2 for col in NUMERICAL_FEATURE_COLS}])

        # Severe exfiltration anomaly (after-hours USB, 200 external emails, 500 file copies)
        self.anomaly_row = pd.DataFrame([{
            "logon_count": 5,
            "logoff_count": 2,
            "after_hours_logon_count": 3,
            "after_hours_activity_count": 50,
            "usb_connect_count": 10,
            "usb_disconnect_count": 10,
            "file_access_count": 300,
            "email_internal_count": 5,
            "email_external_count": 250,
            "email_attachment_count": 80,
            "email_total_bytes": 5000000,
            "http_request_count": 20,
            "unique_pcs_used": 4,
            "unique_usb_devices": 3
        }])

    def test_rule_engine_baseline(self):
        engine = RuleEngineBaseline()
        score_normal = engine.predict_dataframe(self.normal_row)[0]
        score_anomaly = engine.predict_dataframe(self.anomaly_row)[0]

        self.assertGreaterEqual(score_normal, 0.0)
        self.assertLessEqual(score_normal, 1.0)
        self.assertGreater(score_anomaly, score_normal, "Exfiltration row must trigger higher rule score.")

    def test_isolation_forest_baseline(self):
        iso = IsolationForestBaseline(n_estimators=20, random_state=42)
        iso.fit(self.train_df)

        score_norm = iso.predict_anomaly_scores(self.normal_row)[0]
        score_anom = iso.predict_anomaly_scores(self.anomaly_row)[0]

        self.assertTrue(0.0 <= score_norm <= 1.0)
        self.assertTrue(0.0 <= score_anom <= 1.0)
        self.assertGreater(score_anom, score_norm, "Isolation Forest must assign higher score to volumetric outlier.")

    def test_autoencoder_baseline(self):
        ae = AutoencoderBaseline(epochs=3, batch_size=16, latent_dim=4, device="cpu")
        ae.fit(self.train_df)

        score_norm = ae.predict_anomaly_scores(self.normal_row)[0]
        score_anom = ae.predict_anomaly_scores(self.anomaly_row)[0]

        self.assertTrue(0.0 <= score_norm <= 1.0)
        self.assertTrue(0.0 <= score_anom <= 1.0)
        self.assertGreater(score_anom, score_norm, "Autoencoder reconstruction error must be higher on exfiltration row.")

    def test_deeplog_lstm_baseline(self):
        normal_sessions = [
            UserSession(
                session_id=f"S{i}",
                user_id="U1",
                pc_id="PC-1",
                start_time=datetime(2010, 5, 1, 9, 0),
                end_time=datetime(2010, 5, 1, 10, 0),
                action_tokens=["Logon", "HTTP_Request", "File_Access", "Email_Internal", "Logoff"]
            ) for i in range(15)
        ]

        deeplog = DeepLogLstmBaseline(epochs=3, batch_size=8, device="cpu")
        deeplog.fit(normal_sessions)

        normal_test = normal_sessions[0]
        anomalous_test = UserSession(
            session_id="S_ANOM",
            user_id="U1",
            pc_id="PC-1",
            start_time=datetime(2010, 5, 1, 2, 0),
            end_time=datetime(2010, 5, 1, 2, 10),
            # Rare / anomalous sequence of actions
            action_tokens=["USB_Connect", "File_Access", "Email_External"]
        )

        score_norm = deeplog.score_session(normal_test)
        score_anom = deeplog.score_session(anomalous_test)

        self.assertTrue(0.0 <= score_norm <= 1.0)
        self.assertTrue(0.0 <= score_anom <= 1.0)
        self.assertGreater(score_anom, score_norm, "DeepLog surprise should be higher for uncommon sequence.")


if __name__ == "__main__":
    unittest.main()
