"""
Unit tests for Sub-Detector 1: Hierarchical Circular Temporal Modeling (von Mises KDE).
"""

from datetime import datetime, timedelta
import math
import unittest

from src.detectors.time_detector import (
    CircularVonMisesKDE,
    TimeAnomalyDetector,
    timestamp_to_radians,
)
from src.ingestion.schemas import LogonActivity, LogSource, UnifiedEvent


class TestTimeDetector(unittest.TestCase):
    def test_timestamp_to_radians_mapping(self):
        # Midnight: 0.0 rad
        t_midnight = datetime(2010, 5, 12, 0, 0, 0)
        self.assertAlmostEqual(timestamp_to_radians(t_midnight), 0.0, places=4)

        # Noon: pi rad (~3.14159)
        t_noon = datetime(2010, 5, 12, 12, 0, 0)
        self.assertAlmostEqual(timestamp_to_radians(t_noon), math.pi, places=4)

        # 6 AM: pi/2 rad (~1.57079)
        t_6am = datetime(2010, 5, 12, 6, 0, 0)
        self.assertAlmostEqual(timestamp_to_radians(t_6am), math.pi / 2.0, places=4)

        # 6 PM: 3*pi/2 rad (~4.71238)
        t_6pm = datetime(2010, 5, 12, 18, 0, 0)
        self.assertAlmostEqual(timestamp_to_radians(t_6pm), 1.5 * math.pi, places=4)

    def test_circular_von_mises_density_peaks(self):
        # 10 observations concentrated at 9:00 AM
        nine_am_rad = timestamp_to_radians(datetime(2010, 5, 12, 9, 0, 0))
        kde = CircularVonMisesKDE(kappa=10.0).fit([nine_am_rad] * 10)

        # Density at 9:00 AM should be dramatically higher than at 3:00 AM
        three_am_rad = timestamp_to_radians(datetime(2010, 5, 12, 3, 0, 0))
        d_peak = kde.density(nine_am_rad)
        d_off = kde.density(three_am_rad)

        self.assertGreater(d_peak, d_off * 100.0, "Density at peak hour must exceed off-hours by orders of magnitude.")

    def test_time_anomaly_detector_scoring_and_attribution(self):
        detector = TimeAnomalyDetector(kappa=10.0, eta=0.05, alpha=0.7)

        # Train on regular 9am - 5pm workday events across 2 weeks
        train_events = []
        base_date = datetime(2010, 5, 10)  # Monday
        for day_offset in range(10):
            cur_date = base_date + timedelta(days=day_offset)
            if cur_date.weekday() >= 5:
                continue
            for hour in [9, 11, 14, 16]:
                dt = cur_date.replace(hour=hour, minute=15)
                train_events.append(
                    UnifiedEvent(f"EV_{day_offset}_{hour}", dt, "USER_CORP", "PC-10", LogSource.LOGON, "Logon")
                )

        detector.fit_historical_events(train_events)

        # Normal test day: 9:30 AM, 1:15 PM, 4:45 PM
        normal_day = [
            UnifiedEvent("N1", datetime(2010, 5, 25, 9, 30), "USER_CORP", "PC-10", LogSource.LOGON, "Logon"),
            UnifiedEvent("N2", datetime(2010, 5, 25, 13, 15), "USER_CORP", "PC-10", LogSource.HTTP, "HttpRequest"),
            UnifiedEvent("N3", datetime(2010, 5, 25, 16, 45), "USER_CORP", "PC-10", LogSource.LOGON, "Logoff"),
        ]
        score_normal, worst_norm = detector.score_user_day(normal_day)

        # Anomalous test day: includes a rogue 2:45 AM logon
        rogue_event = UnifiedEvent(
            "ANOM_ROGUE", datetime(2010, 5, 26, 2, 45), "USER_CORP", "PC-10", LogSource.LOGON, "Logon"
        )
        anomalous_day = [
            rogue_event,
            UnifiedEvent("A1", datetime(2010, 5, 26, 10, 0), "USER_CORP", "PC-10", LogSource.LOGON, "Logon"),
            UnifiedEvent("A2", datetime(2010, 5, 26, 15, 0), "USER_CORP", "PC-10", LogSource.LOGON, "Logoff"),
        ]
        score_anom, worst_anom = detector.score_user_day(anomalous_day)

        # Assertions
        self.assertTrue(0.0 <= score_normal <= 1.0)
        self.assertTrue(0.0 <= score_anom <= 1.0)
        self.assertGreater(score_anom, score_normal, "2:45 AM rogue logon must produce higher temporal anomaly score.")
        
        # Verify SOC root-cause attribution points specifically to the 2:45 AM event
        self.assertIsNotNone(worst_anom)
        self.assertEqual(worst_anom.event_id, "ANOM_ROGUE", "Worst event attribution must identify the 2:45 AM logon.")


if __name__ == "__main__":
    unittest.main()
