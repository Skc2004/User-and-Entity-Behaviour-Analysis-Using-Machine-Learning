"""
Unit tests for Phase 7: EVTScoreCalibrator, MultiModalRiskFusion, and ExplainabilityAttributor.
"""

from datetime import date, datetime
import unittest
import numpy as np

from src.explainability.attribution import ExplainabilityAttributor
from src.fusion.evt_calibrator import EVTScoreCalibrator
from src.fusion.risk_fusion import MultiModalRiskFusion
from src.ingestion.schemas import LogSource, UnifiedEvent


class TestFusionAndExplainability(unittest.TestCase):
    def test_evt_score_calibrator_tail_mapping(self):
        np.random.seed(42)
        # Normal baseline scores between 0.1 and 0.5 with a few tail samples up to 0.8
        baseline_scores = np.random.beta(a=2.0, b=5.0, size=500)

        calibrator = EVTScoreCalibrator(threshold_quantile=0.95)
        calibrator.fit(baseline_scores)

        self.assertTrue(calibrator.is_fitted)
        self.assertGreater(calibrator.threshold, 0.0)

        # Inlier score (below 95th percentile)
        c_inlier = calibrator.calibrate(0.15)
        self.assertLessEqual(c_inlier, 0.95)

        # Extreme tail outlier (far exceeding threshold)
        c_extreme = calibrator.calibrate(1.50)
        self.assertGreater(c_extreme, 0.98, "Extreme outlier must calibrate to upper tail severity > 0.98.")

    def test_multimodal_risk_fusion_amplification_and_suppression(self):
        fusion = MultiModalRiskFusion(w_time=1.0, w_count=1.0, w_pattern=1.0)

        # Case 1: Multi-modal joint evidence amplification
        # Both Time and Count are high (0.90 each), Pattern is normal (0.10)
        risk_joint, _ = fusion.fuse(raw_time=0.90, raw_count=0.90, raw_pattern=0.10, method="evt_probabilistic_or")
        # 1 - (1 - 0.9)(1 - 0.9)(1 - 0.1) = 1 - (0.1 * 0.1 * 0.9) = 1 - 0.009 = 0.991
        self.assertGreater(risk_joint, 0.98, "Simultaneous Time and Count anomalies must amplify joint risk toward 1.0.")

        # Case 2: Isolated mild anomaly suppression
        # Time is mild (0.40), others zero
        risk_mild, _ = fusion.fuse(raw_time=0.40, raw_count=0.0, raw_pattern=0.0, method="evt_probabilistic_or")
        self.assertAlmostEqual(risk_mild, 0.40, places=2)

        # Case 3: Comparison with baseline fusion methods (mean and max)
        risk_mean, _ = fusion.fuse(raw_time=0.90, raw_count=0.90, raw_pattern=0.10, method="mean")
        self.assertAlmostEqual(risk_mean, 0.6333, places=3, msg="Mean dilution artificially downplays multi-modal threat.")
        self.assertGreater(risk_joint, risk_mean, "Probabilistic OR must be more sensitive to multi-modal spikes than mean.")

    def test_explainability_attribution_and_evidence_generation(self):
        calibrated = {"time": 0.85, "count": 0.35, "pattern": 0.10}
        worst_event = UnifiedEvent(
            event_id="EVT_99",
            timestamp=datetime(2010, 5, 12, 2, 45, 0),
            user_id="INSIDER_01",
            pc_id="PC-SECURE-SERVER",
            source=LogSource.LOGON,
            activity_type="Logon"
        )
        count_attr = {"usb_connect_count": 0.70, "email_external_count": 0.30}
        pattern_transition = "Unusual transition: 'USB_Connect' -> 'File_Access' on Novel_PC"

        explanation = ExplainabilityAttributor.generate_explanation(
            user_id="INSIDER_01",
            cal_date=date(2010, 5, 12),
            unified_risk=0.935,
            calibrated_severities=calibrated,
            worst_time_event=worst_event,
            count_attribution=count_attr,
            worst_pattern_transition=pattern_transition
        )

        self.assertEqual(explanation.risk_level, "CRITICAL")
        self.assertEqual(explanation.primary_driver, "TIME")
        
        # Verify attribution weights sum to 1.0
        weights_sum = sum(explanation.attribution_weights.values())
        self.assertAlmostEqual(weights_sum, 1.0, places=3)
        self.assertGreater(explanation.attribution_weights["time"], explanation.attribution_weights["count"])

        # Verify evidence drilldown
        self.assertIn("time_anomaly", explanation.evidence)
        self.assertEqual(explanation.evidence["time_anomaly"]["activity"], "Logon")
        self.assertEqual(explanation.evidence["time_anomaly"]["workstation"], "PC-SECURE-SERVER")
        self.assertIn("volumetric_spikes", explanation.evidence)
        self.assertIn("sequential_anomaly", explanation.evidence)


if __name__ == "__main__":
    unittest.main()
