"""
Traditional SIEM Rule-Based Heuristic Baseline.

Simulates traditional Security Information and Event Management (SIEM) correlation rules 
(e.g., Splunk / ArcSight / QRadar threshold rules) widely deployed in corporate SOCs:
1. Rule 1: Logon outside standard business hours (08:00 - 18:00) or on weekends.
2. Rule 2: Connecting removable media (USB) during after-hours.
3. Rule 3: Bulk external emails (exceeding standard daily volume).
4. Rule 4: Hopping across multiple distinct workstations in a single day.
5. Rule 5: Massive file access / copy spikes.

Outputs a normalized rule-violation risk score in [0, 1].
"""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class RuleEngineBaseline:
    """
    Standard SIEM rule-based detection engine.
    
    Attributes:
        weights: Dictionary mapping rule names to their relative severity weights.
    """

    def __init__(
        self,
        max_external_email_threshold: int = 15,
        max_file_access_threshold: int = 50,
        max_pcs_per_day_threshold: int = 2
    ):
        self.max_external_email_threshold = max_external_email_threshold
        self.max_file_access_threshold = max_file_access_threshold
        self.max_pcs_per_day_threshold = max_pcs_per_day_threshold

        # Severity weights reflecting typical SIEM alert triage rules
        self.weights = {
            "after_hours_logon": 1.5,
            "after_hours_usb": 3.0,
            "bulk_external_email": 2.5,
            "excessive_file_access": 2.0,
            "workstation_hopping": 2.0
        }
        self.max_possible_weight = sum(self.weights.values())

    def evaluate_user_day(self, row: pd.Series) -> float:
        """
        Evaluates a single user-day feature record against static heuristic rules.
        
        Returns:
            Continuous anomaly score in [0, 1].
        """
        score = 0.0

        # Rule 1: After-hours logon
        if row.get("after_hours_logon_count", 0) > 0:
            score += self.weights["after_hours_logon"]

        # Rule 2: USB connection after hours
        if row.get("usb_connect_count", 0) > 0 and row.get("after_hours_activity_count", 0) > 0:
            score += self.weights["after_hours_usb"]

        # Rule 3: High external email volume
        if row.get("email_external_count", 0) > self.max_external_email_threshold:
            score += self.weights["bulk_external_email"]

        # Rule 4: Excessive file accesses
        if row.get("file_access_count", 0) > self.max_file_access_threshold:
            score += self.weights["excessive_file_access"]

        # Rule 5: Workstation hopping (using > 2 distinct PCs in one day)
        if row.get("unique_pcs_used", 0) > self.max_pcs_per_day_threshold:
            score += self.weights["workstation_hopping"]

        # Normalize to [0, 1]
        return min(1.0, score / self.max_possible_weight)

    def predict_dataframe(self, df: pd.DataFrame) -> np.ndarray:
        """
        Computes rule-based anomaly scores across an entire user-day DataFrame.
        """
        scores = df.apply(self.evaluate_user_day, axis=1).to_numpy(dtype=np.float32)
        return scores
