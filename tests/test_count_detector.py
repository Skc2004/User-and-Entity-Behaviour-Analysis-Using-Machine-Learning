"""
Unit tests for Sub-Detector 2: Robust Peer-Normalized Volumetric Anomaly Engine.
"""

from datetime import datetime
import unittest
import numpy as np
import pandas as pd

from src.baselines.isolation_forest import NUMERICAL_FEATURE_COLS
from src.detectors.count_detector import CountAnomalyDetector, compute_median_and_mad


class TestCountDetector(unittest.TestCase):
    def test_robust_mad_resilience_to_outliers(self):
        # 20 standard samples around 10
        normal_samples = np.array([9, 10, 11, 10, 10, 9, 11, 10, 10, 10] * 2, dtype=np.float64)
        med_clean, mad_clean = compute_median_and_mad(normal_samples)

        # Contaminate with 1 extreme outlier (e.g. 5,000)
        contaminated = np.append(normal_samples, [5000.0])
        med_contam, mad_contam = compute_median_and_mad(contaminated)

        # Standard mean and std would be destroyed by 5,000; MAD and median should stay near 10 and ~1.48
        self.assertAlmostEqual(med_clean, med_contam, delta=1.0)
        self.assertAlmostEqual(mad_clean, mad_contam, delta=1.5)
        self.assertLess(mad_contam, 5.0, "Robust MAD must resist extreme outlier inflation.")

    def test_count_anomaly_scoring_and_attribution(self):
        np.random.seed(42)
        n_samples = 40

        # Create training history where engineers rarely use USB or send external emails
        train_rows = []
        for i in range(n_samples):
            row = {col: 1 for col in NUMERICAL_FEATURE_COLS}
            row["user_id"] = f"ENG_{i%4}"
            row["role"] = "Software Engineer"
            row["usb_connect_count"] = 0
            row["email_external_count"] = 1
            train_rows.append(row)
        train_df = pd.DataFrame(train_rows)

        detector = CountAnomalyDetector(n_estimators=20, random_state=42)
        detector.fit_historical_user_days(train_df)

        # 1. Normal engineer day: 0 USB, 1 external email
        normal_day = pd.Series({
            "user_id": "ENG_0",
            "role": "Software Engineer",
            **{col: 1 for col in NUMERICAL_FEATURE_COLS},
            "usb_connect_count": 0,
            "email_external_count": 1
        })
        score_norm, attr_norm = detector.score_user_day(normal_day)

        # 2. Exfiltration day: 15 USB connections and 120 external emails
        anom_day = pd.Series({
            "user_id": "ENG_0",
            "role": "Software Engineer",
            **{col: 1 for col in NUMERICAL_FEATURE_COLS},
            "usb_connect_count": 15,
            "email_external_count": 120,
            "file_access_count": 80
        })
        score_anom, attr_anom = detector.score_user_day(anom_day)

        # Assertions
        self.assertTrue(0.0 <= score_norm <= 1.0)
        self.assertTrue(0.0 <= score_anom <= 1.0)
        self.assertGreater(score_anom, score_norm, "USB exfiltration day must score higher than normal day.")

        # Attribution checks
        self.assertIn("usb_connect_count", attr_anom, "Attribution must isolate USB connect spike.")
        self.assertIn("email_external_count", attr_anom, "Attribution must isolate external email spike.")
        total_attr = sum(attr_anom.values())
        self.assertAlmostEqual(total_attr, 1.0, places=2, msg="Attribution weights must sum to 1.0.")

    def test_peer_group_role_contextualization(self):
        # Baseline where HR personnel normally send 50 external emails/day,
        # but Engineers send 1 external email/day.
        train_rows = []
        for _ in range(20):
            # HR normal
            train_rows.append({
                "user_id": "HR_USER",
                "role": "Recruiter",
                **{col: 1 for col in NUMERICAL_FEATURE_COLS},
                "email_external_count": 50
            })
            # Eng normal
            train_rows.append({
                "user_id": "ENG_USER",
                "role": "Software Engineer",
                **{col: 1 for col in NUMERICAL_FEATURE_COLS},
                "email_external_count": 1
            })
        train_df = pd.DataFrame(train_rows)

        detector = CountAnomalyDetector(n_estimators=20, random_state=42)
        detector.fit_historical_user_days(train_df)

        # HR sending 55 emails (normal for recruiters)
        hr_test = pd.Series({
            "user_id": "HR_NEW",
            "role": "Recruiter",
            **{col: 1 for col in NUMERICAL_FEATURE_COLS},
            "email_external_count": 55
        })
        score_hr, _ = detector.score_user_day(hr_test)

        # Engineer sending 55 emails (abnormal for engineers)
        eng_test = pd.Series({
            "user_id": "ENG_NEW",
            "role": "Software Engineer",
            **{col: 1 for col in NUMERICAL_FEATURE_COLS},
            "email_external_count": 55
        })
        score_eng, _ = detector.score_user_day(eng_test)

        self.assertGreater(
            score_eng, score_hr,
            "Engineer sending 55 emails must be flagged with higher anomaly than Recruiter sending 55 emails."
        )


if __name__ == "__main__":
    unittest.main()
