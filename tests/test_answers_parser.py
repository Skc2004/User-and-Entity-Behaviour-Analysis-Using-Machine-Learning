"""
Unit tests for CERT ground truth answer key parser.
"""

from datetime import datetime
import tempfile
import unittest
from pathlib import Path

from src.ingestion.answers_parser import CERTAnswersParser, InsiderIncident


class TestCERTAnswersParser(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.answers_file = Path(self.temp_dir.name) / "insiders.csv"

        # Create a mock CERT insiders.csv
        content = (
            "scenario,details,user,start,end\n"
            "1,Data theft via thumb drive,ACM2278,05/12/2011 08:30:00,05/15/2011 17:45:00\n"
            "2,Job site browsing and IP exfiltration,CMP2946,08/01/2011 09:00:00,08/10/2011 18:00:00\n"
            "3,IT admin unauthorized access,MBG3183,10/05/2011 22:15:00,10/05/2011 23:45:00\n"
        )
        with open(self.answers_file, "w", encoding="utf-8") as f:
            f.write(content)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_load_insiders_file(self):
        parser = CERTAnswersParser(self.answers_file)
        self.assertEqual(len(parser.incidents), 3)
        self.assertEqual(len(parser.malicious_users), 3)
        self.assertIn("ACM2278", parser.malicious_users)
        self.assertIn("CMP2946", parser.malicious_users)
        self.assertIn("MBG3183", parser.malicious_users)

    def test_is_malicious_date_check(self):
        parser = CERTAnswersParser(self.answers_file)

        # Within scenario 1 window (2011-05-13)
        is_mal, scen = parser.is_malicious("ACM2278", "2011-05-13")
        self.assertTrue(is_mal)
        self.assertEqual(scen, 1)

        # Outside scenario 1 window (2011-05-20)
        is_mal_after, scen_after = parser.is_malicious("ACM2278", "2011-05-20")
        self.assertFalse(is_mal_after)
        self.assertIsNone(scen_after)

        # Benign user
        is_mal_benign, _ = parser.is_malicious("BENIGN_USER", "2011-05-13")
        self.assertFalse(is_mal_benign)

    def test_is_malicious_datetime_check(self):
        parser = CERTAnswersParser(self.answers_file)

        dt_attack = datetime(2011, 10, 5, 23, 0, 0)
        is_mal, scen = parser.is_malicious("MBG3183", dt_attack)
        self.assertTrue(is_mal)
        self.assertEqual(scen, 3)

        dt_normal = datetime(2011, 10, 5, 12, 0, 0)
        is_mal_normal, _ = parser.is_malicious("MBG3183", dt_normal)
        self.assertFalse(is_mal_normal)


if __name__ == "__main__":
    unittest.main()
