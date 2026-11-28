"""
Unit tests for data ingestion, LDAP directory resolution, and temporal splitting.
"""

from datetime import datetime
from pathlib import Path
import tempfile
import unittest
import pandas as pd

from src.ingestion.schemas import LogSource, UnifiedEvent
from src.ingestion.ldap_parser import LdapDirectory
from src.ingestion.temporal_splitter import ChronologicalSplitter


class TestTemporalSplitter(unittest.TestCase):
    def setUp(self):
        self.split_date = datetime(2010, 12, 1)
        self.splitter = ChronologicalSplitter(
            split_date=self.split_date,
            train_start_date=datetime(2010, 1, 1),
            test_end_date=datetime(2011, 6, 1)
        )

    def test_chronological_dataframe_split_guarantee(self):
        dates = [
            datetime(2010, 5, 10, 9, 0),
            datetime(2010, 11, 30, 23, 59),
            datetime(2010, 12, 1, 0, 1),
            datetime(2011, 2, 15, 14, 0),
        ]
        df = pd.DataFrame({
            "date": dates,
            "user": ["U1", "U2", "U1", "U3"],
            "count": [10, 25, 30, 5]
        })

        train_df, test_df = self.splitter.split_dataframe(df, timestamp_col="date")

        self.assertEqual(len(train_df), 2)
        self.assertEqual(len(test_df), 2)
        # Verify strict zero leakage
        self.assertLess(train_df["date"].max(), test_df["date"].min())
        self.assertLess(train_df["date"].max(), self.split_date)
        self.assertGreaterEqual(test_df["date"].min(), self.split_date)

    def test_event_stream_split(self):
        events = [
            UnifiedEvent(
                event_id="E1",
                timestamp=datetime(2010, 8, 1, 10, 0),
                user_id="U1",
                pc_id="PC-1",
                source=LogSource.LOGON,
                activity_type="Logon"
            ),
            UnifiedEvent(
                event_id="E2",
                timestamp=datetime(2011, 1, 15, 11, 0),
                user_id="U1",
                pc_id="PC-1",
                source=LogSource.LOGON,
                activity_type="Logon"
            ),
        ]

        train_ev, test_ev = self.splitter.split_event_stream(iter(events))
        self.assertEqual(len(train_ev), 1)
        self.assertEqual(len(test_ev), 1)
        self.assertEqual(train_ev[0].event_id, "E1")
        self.assertEqual(test_ev[0].event_id, "E2")


class TestLdapDirectory(unittest.TestCase):
    def setUp(self):
        # Create a temporary directory mimicking CERT's LDAP/ folder
        self.temp_dir = tempfile.TemporaryDirectory()
        ldap_path = Path(self.temp_dir.name)

        # Snapshot 1: 2010-01.csv
        snap1_data = {
            "employee_name": ["Alice Smith", "Bob Jones", "Charlie Brown"],
            "user_id": ["AS01", "BJ02", "CB03"],
            "email": ["alice@dtaa.com", "bob@dtaa.com", "charlie@dtaa.com"],
            "role": ["Software Engineer", "Software Engineer", "IT Administrator"],
            "projects": ["Alpha", "Alpha", "SysAdmin"],
            "business_unit": ["R&D", "R&D", "Ops"],
            "functional_unit": ["Engineering", "Engineering", "IT"],
            "department": ["Computer Science", "Computer Science", "Infrastructure"],
            "team": ["Core", "Core", "Network"],
            "supervisor": ["Manager1", "Manager1", "Director1"]
        }
        pd.DataFrame(snap1_data).to_csv(ldap_path / "2010-01.csv", index=False)

        # Snapshot 2: 2010-06.csv (Alice promoted to Lead Engineer)
        snap2_data = snap1_data.copy()
        snap2_data["role"] = ["Lead Engineer", "Software Engineer", "IT Administrator"]
        pd.DataFrame(snap2_data).to_csv(ldap_path / "2010-06.csv", index=False)

        self.directory = LdapDirectory(ldap_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_user_role_lookup_and_time_awareness(self):
        # In March 2010, Alice is Software Engineer
        record_march = self.directory.get_user_record("AS01", datetime(2010, 3, 15))
        self.assertIsNotNone(record_march)
        self.assertEqual(record_march.role, "Software Engineer")

        # In July 2010, Alice is Lead Engineer
        record_july = self.directory.get_user_record("AS01", datetime(2010, 7, 1))
        self.assertIsNotNone(record_july)
        self.assertEqual(record_july.role, "Lead Engineer")

    def test_peer_group_resolution(self):
        # In Jan 2010, Alice's role peers should be Bob (same role, excluding Alice herself)
        peers = self.directory.get_peer_users("AS01", datetime(2010, 1, 15), match_level="role")
        self.assertIn("BJ02", peers)
        self.assertNotIn("AS01", peers)  # Should not include self
        self.assertNotIn("CB03", peers)  # Charlie is IT Admin, not Software Engineer


if __name__ == "__main__":
    unittest.main()
