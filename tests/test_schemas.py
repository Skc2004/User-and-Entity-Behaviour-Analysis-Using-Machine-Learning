"""
Unit tests for data schemas and unified event representation using Python standard unittest.
"""

from datetime import datetime
import unittest
from src.ingestion.schemas import UnifiedEvent, LogSource, LogonActivity, UserDayActivitySummary


class TestSchemas(unittest.TestCase):
    def test_unified_event_after_hours_detection(self):
        # Regular weekday during work hours (Wednesday 14:30)
        workday_event = UnifiedEvent(
            event_id="{A1B2C3D4}",
            timestamp=datetime(2010, 5, 12, 14, 30, 0),
            user_id="ACM2278",
            pc_id="PC-1482",
            source=LogSource.LOGON,
            activity_type=LogonActivity.LOGON.value
        )
        self.assertFalse(workday_event.is_after_hours(8, 18), "Workday 2:30 PM should be normal hours.")

        # Late night weekday (Thursday 02:45 AM)
        night_event = UnifiedEvent(
            event_id="{B2C3D4E5}",
            timestamp=datetime(2010, 5, 13, 2, 45, 0),
            user_id="ACM2278",
            pc_id="PC-1482",
            source=LogSource.LOGON,
            activity_type=LogonActivity.LOGON.value
        )
        self.assertTrue(night_event.is_after_hours(8, 18), "2:45 AM must be detected as after-hours.")

        # Weekend day (Saturday 11:00 AM)
        weekend_event = UnifiedEvent(
            event_id="{C3D4E5F6}",
            timestamp=datetime(2010, 5, 15, 11, 0, 0),
            user_id="ACM2278",
            pc_id="PC-1482",
            source=LogSource.DEVICE,
            activity_type="Connect"
        )
        self.assertTrue(weekend_event.is_after_hours(8, 18), "Saturday activity must be marked after-hours.")

    def test_user_day_activity_summary_initialization(self):
        summary = UserDayActivitySummary(
            user_id="HBR0824",
            date=datetime(2010, 6, 1),
            role="IT Administrator",
            department="Information Technology"
        )
        self.assertEqual(summary.logon_count, 0)
        self.assertEqual(summary.usb_connect_count, 0)
        self.assertEqual(summary.unique_pcs_used, 0)
        self.assertEqual(summary.role, "IT Administrator")


if __name__ == "__main__":
    unittest.main()
