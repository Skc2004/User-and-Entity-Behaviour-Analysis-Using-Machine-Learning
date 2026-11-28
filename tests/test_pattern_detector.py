"""
Unit tests for Sub-Detector 3: Contextualized Action-Entity Sequence Transformer.
"""

from datetime import datetime
import unittest

from src.detectors.pattern_detector import (
    ACTION_VOCAB,
    ContextualSequenceDataset,
    PatternAnomalyDetector,
)
from src.features.entity_tracker import EntityNoveltyTracker
from src.features.sessionizer import UserSession


class TestPatternDetector(unittest.TestCase):
    def test_contextual_sequence_dataset_sliding_window(self):
        # 1 session with 4 actions, 4 entity contexts, role=2
        actions = [2, 9, 6, 3]  # Logon, HTTP, File, Logoff
        entities = [1, 1, 1, 1]  # Known_PC
        role_idx = 2

        dataset = ContextualSequenceDataset([(actions, entities, role_idx)], window_size=3)
        self.assertEqual(len(dataset), 3, "4-item sequence with window 3 should produce 3 transitions.")

        # Inspect first transition (predicting actions[1]=9 from [0, 0, actions[0]=2])
        acts, ents, r, target = dataset[0]
        self.assertEqual(target.item(), 9)
        self.assertEqual(r.item(), 2)
        self.assertEqual(acts[-1].item(), 2)

    def test_pattern_anomaly_scoring_and_novel_entity_penalty(self):
        tracker = EntityNoveltyTracker(total_enterprise_users=50)
        detector = PatternAnomalyDetector(
            entity_tracker=tracker,
            epochs=3,
            batch_size=8,
            device="cpu",
            gamma=0.6
        )

        # Baseline training: user repeatedly executes normal routine on PC-HOME
        train_sessions = [
            UserSession(
                session_id=f"S_TR_{i}",
                user_id="USER_DEV",
                pc_id="PC-HOME",
                start_time=datetime(2010, 5, 1, 9, 0),
                end_time=datetime(2010, 5, 1, 10, 0),
                action_tokens=["Logon", "HTTP_Request", "File_Access", "Email_Internal", "Logoff"]
            )
            for i in range(20)
        ]
        detector.fit_historical_sessions(train_sessions)

        # 1. Normal session on known PC
        normal_session = UserSession(
            session_id="S_NORM",
            user_id="USER_DEV",
            pc_id="PC-HOME",
            start_time=datetime(2010, 5, 15, 9, 0),
            end_time=datetime(2010, 5, 15, 10, 0),
            action_tokens=["Logon", "HTTP_Request", "File_Access", "Email_Internal", "Logoff"]
        )
        score_norm, attr_norm = detector.score_user_day_sessions("USER_DEV", [normal_session])

        # 2. Suspicious exfiltration sequence on an unfamiliar PC
        anom_session = UserSession(
            session_id="S_ANOM",
            user_id="USER_DEV",
            pc_id="PC-FINANCE-SERVER",  # Novel workstation never touched by USER_DEV
            start_time=datetime(2010, 5, 16, 2, 0),
            end_time=datetime(2010, 5, 16, 2, 15),
            action_tokens=["USB_Connect", "File_Access", "Email_External"]
        )
        score_anom, attr_anom = detector.score_user_day_sessions("USER_DEV", [anom_session])

        # Assertions
        self.assertTrue(0.0 <= score_norm <= 1.0)
        self.assertTrue(0.0 <= score_anom <= 1.0)
        self.assertGreater(score_anom, score_norm, "Anomalous sequence on novel server must trigger higher score.")

        # Root-cause explainability check
        self.assertIsNotNone(attr_anom, "Attribution transition string must be generated for anomalous session.")
        self.assertIn("transition", attr_anom.lower())


if __name__ == "__main__":
    unittest.main()
