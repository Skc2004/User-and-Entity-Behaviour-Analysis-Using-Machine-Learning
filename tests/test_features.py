"""
Unit tests for Phase 2: UserDayExtractor, Sessionizer, and EntityNoveltyTracker.
"""

from datetime import datetime, timedelta
import unittest
import pandas as pd

from src.features.entity_tracker import EntityNoveltyTracker
from src.features.sessionizer import Sessionizer
from src.features.user_day_extractor import UserDayExtractor
from src.ingestion.schemas import LogonActivity, LogSource, UnifiedEvent


class TestUserDayExtractor(unittest.TestCase):
    def test_daily_aggregation_and_counts(self):
        t1 = datetime(2010, 5, 12, 9, 0)
        t2 = datetime(2010, 5, 12, 10, 30)
        t3 = datetime(2010, 5, 12, 22, 15)  # After hours
        t4 = datetime(2010, 5, 13, 9, 30)   # Next day

        events = [
            UnifiedEvent("E1", t1, "USER_A", "PC-100", LogSource.LOGON, LogonActivity.LOGON.value),
            UnifiedEvent("E2", t2, "USER_A", "PC-100", LogSource.DEVICE, "Connect"),
            UnifiedEvent("E3", t3, "USER_A", "PC-200", LogSource.LOGON, LogonActivity.LOGON.value),
            UnifiedEvent("E4", t4, "USER_A", "PC-100", LogSource.FILE, "FileAccess"),
        ]

        extractor = UserDayExtractor()
        df = extractor.process_events(iter(events))

        self.assertEqual(len(df), 2, "Should create exactly 2 user-days (May 12 and May 13).")

        may12 = df[df["date"] == t1.date()].iloc[0]
        self.assertEqual(may12["logon_count"], 2)
        self.assertEqual(may12["after_hours_logon_count"], 1)
        self.assertEqual(may12["usb_connect_count"], 1)
        self.assertEqual(may12["unique_pcs_used"], 2)  # PC-100 and PC-200

        may13 = df[df["date"] == t4.date()].iloc[0]
        self.assertEqual(may13["file_access_count"], 1)
        self.assertEqual(may13["logon_count"], 0)


class TestSessionizer(unittest.TestCase):
    def test_session_boundary_on_logoff(self):
        t0 = datetime(2010, 5, 12, 9, 0)
        events = [
            UnifiedEvent("E1", t0, "U1", "PC-1", LogSource.LOGON, "Logon"),
            UnifiedEvent("E2", t0 + timedelta(minutes=5), "U1", "PC-1", LogSource.HTTP, "HttpRequest"),
            UnifiedEvent("E3", t0 + timedelta(minutes=10), "U1", "PC-1", LogSource.LOGON, "Logoff"),
        ]

        sessionizer = Sessionizer(idle_timeout_minutes=30)
        sessions = list(sessionizer.sessionize_stream(iter(events)))

        self.assertEqual(len(sessions), 1)
        session = sessions[0]
        self.assertEqual(session.user_id, "U1")
        self.assertEqual(session.pc_id, "PC-1")
        self.assertEqual(session.action_tokens, ["Logon", "HTTP_Request", "Logoff"])
        self.assertEqual(session.duration_seconds, 600.0)

    def test_session_boundary_on_idle_timeout(self):
        t0 = datetime(2010, 5, 12, 9, 0)
        events = [
            UnifiedEvent("E1", t0, "U1", "PC-1", LogSource.LOGON, "Logon"),
            # Inactivity jump of 45 minutes (> 30 min idle threshold)
            UnifiedEvent("E2", t0 + timedelta(minutes=45), "U1", "PC-1", LogSource.FILE, "FileAccess"),
        ]

        sessionizer = Sessionizer(idle_timeout_minutes=30)
        sessions = list(sessionizer.sessionize_stream(iter(events)))

        self.assertEqual(len(sessions), 2, "45-min idle jump must split into 2 separate sessions.")
        self.assertEqual(sessions[0].action_tokens, ["Logon"])
        self.assertEqual(sessions[1].action_tokens, ["File_Access"])

    def test_session_boundary_on_workstation_switch(self):
        t0 = datetime(2010, 5, 12, 9, 0)
        events = [
            UnifiedEvent("E1", t0, "U1", "PC-1", LogSource.LOGON, "Logon"),
            # Switch to a different workstation within 2 minutes
            UnifiedEvent("E2", t0 + timedelta(minutes=2), "U1", "PC-2", LogSource.LOGON, "Logon"),
        ]

        sessionizer = Sessionizer(idle_timeout_minutes=30)
        sessions = list(sessionizer.sessionize_stream(iter(events)))

        self.assertEqual(len(sessions), 2, "Switching PCs must trigger a new session.")
        self.assertEqual(sessions[0].pc_id, "PC-1")
        self.assertEqual(sessions[1].pc_id, "PC-2")


class TestEntityNoveltyTracker(unittest.TestCase):
    def test_first_time_entity_detection_and_iuf(self):
        tracker = EntityNoveltyTracker(total_enterprise_users=100)

        ev1 = UnifiedEvent("E1", datetime(2010, 5, 1), "U1", "PC-SERVER-01", LogSource.LOGON, "Logon")
        is_novel, score1 = tracker.evaluate_and_update(ev1)
        self.assertTrue(is_novel, "First access to PC-SERVER-01 must be flagged novel.")
        self.assertGreater(score1, 0.0)

        # Second access by same user should NOT be novel
        ev2 = UnifiedEvent("E2", datetime(2010, 5, 2), "U1", "PC-SERVER-01", LogSource.LOGON, "Logon")
        is_novel2, score2 = tracker.evaluate_and_update(ev2)
        self.assertFalse(is_novel2, "Subsequent access by same user should not be novel.")
        self.assertEqual(score2, 0.0)

        # Another user accesses PC-SERVER-01: novel for them, but popularity increased
        ev3 = UnifiedEvent("E3", datetime(2010, 5, 3), "U2", "PC-SERVER-01", LogSource.LOGON, "Logon")
        is_novel3, score3 = tracker.evaluate_and_update(ev3)
        self.assertTrue(is_novel3)
        self.assertLess(score3, score1, "IUF score decreases as more distinct users adopt the machine.")


if __name__ == "__main__":
    unittest.main()
