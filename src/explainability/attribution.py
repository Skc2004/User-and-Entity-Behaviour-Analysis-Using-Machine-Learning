"""
SOC Explainability and Root-Cause Attribution Engine.

Transforms continuous anomaly scores into auditable, transparent explanations 
for Security Operations Center (SOC) triage analysts.

For every generated alert, this module outputs:
1. Exact percentage attribution vector: [% Time, % Count, % Pattern] summing to 1.0.
2. Structured root-cause evidence drilldown identifying the specific offending log records,
   deviations from peer-group medians, and unusual sequence transitions.
"""

from dataclasses import asdict, dataclass
from datetime import date, datetime
from typing import Any, Dict, List, Optional
import numpy as np

from src.ingestion.schemas import UnifiedEvent


@dataclass
class SocAlertExplanation:
    """
    Structured alert package presented to a security analyst.
    
    Attributes:
        user_id: Employee identifier.
        date: Calendar date of the flagged activity.
        unified_risk: Overall fused risk score R(u, t) in [0, 1].
        risk_level: Triage severity ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL').
        attribution_weights: Relative percentage contribution of each modality (sums to 1.0).
        primary_driver: The modality responsible for the largest share of risk.
        evidence: Concrete contextual clues (worst event, volumetric spikes, sequence surprise).
    """
    user_id: str
    date: str
    unified_risk: float
    risk_level: str
    attribution_weights: Dict[str, float]
    primary_driver: str
    evidence: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ExplainabilityAttributor:
    """
    Constructs explainable triage packages from fused multi-modal anomaly outputs.
    """

    @staticmethod
    def classify_severity(unified_risk: float) -> str:
        """Categorizes numerical risk score into standard SOC priority bands."""
        if unified_risk >= 0.85:
            return "CRITICAL"
        elif unified_risk >= 0.65:
            return "HIGH"
        elif unified_risk >= 0.40:
            return "MEDIUM"
        return "LOW"

    @classmethod
    def generate_explanation(
        cls,
        user_id: str,
        cal_date: date,
        unified_risk: float,
        calibrated_severities: Dict[str, float],
        worst_time_event: Optional[UnifiedEvent] = None,
        count_attribution: Optional[Dict[str, float]] = None,
        worst_pattern_transition: Optional[str] = None
    ) -> SocAlertExplanation:
        """
        Synthesizes raw sub-detector outputs into an explainable SocAlertExplanation.
        """
        c_time = calibrated_severities.get("time", 0.0)
        c_count = calibrated_severities.get("count", 0.0)
        c_pattern = calibrated_severities.get("pattern", 0.0)

        total_severity = c_time + c_count + c_pattern
        if total_severity > 1e-6:
            attr_weights = {
                "time": round(float(c_time / total_severity), 4),
                "count": round(float(c_count / total_severity), 4),
                "pattern": round(float(c_pattern / total_severity), 4)
            }
        else:
            attr_weights = {"time": 0.3333, "count": 0.3333, "pattern": 0.3334}

        # Identify primary driver
        primary_driver = max(attr_weights, key=attr_weights.get).upper()

        # Compile structured evidence
        evidence_dict: Dict[str, Any] = {}

        if worst_time_event:
            evidence_dict["time_anomaly"] = {
                "timestamp": worst_time_event.timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                "activity": worst_time_event.activity_type,
                "workstation": worst_time_event.pc_id,
                "is_after_hours": worst_time_event.is_after_hours()
            }

        if count_attribution:
            # Filter to top contributing volumetric channels
            top_channels = sorted(count_attribution.items(), key=lambda x: x[1], reverse=True)[:3]
            evidence_dict["volumetric_spikes"] = [
                {"channel": ch, "contribution_share": share} for ch, share in top_channels
            ]

        if worst_pattern_transition:
            evidence_dict["sequential_anomaly"] = worst_pattern_transition

        date_str = cal_date.isoformat() if isinstance(cal_date, (date, datetime)) else str(cal_date)

        return SocAlertExplanation(
            user_id=user_id,
            date=date_str,
            unified_risk=round(float(unified_risk), 4),
            risk_level=cls.classify_severity(unified_risk),
            attribution_weights=attr_weights,
            primary_driver=primary_driver,
            evidence=evidence_dict
        )
