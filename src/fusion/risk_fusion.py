"""
Multi-Modal Risk Fusion Engine.

Combines calibrated anomaly probabilities from Sub-Detectors 1 (Time), 2 (Count), and 3 (Pattern) 
into a unified, explainable daily risk score R(u, t) in [0, 1].

Mathematical Formulation:
Given EVT-calibrated tail severity scores c_time, c_count, c_pattern in [0, 1], the probabilistic 
independence copula formulation computes:
    R(u, t) = 1 - prod_{k in {time, count, pattern}} ( 1 - w_k * c_k(u, t) )

Advantages over naive linear averaging:
1. Multi-modal Amplification: When anomalous evidence appears simultaneously across modalities 
   (e.g., off-hours logon AND massive USB copy), the joint risk multiplies toward 1.0 (e.g. 0.999).
2. False-Alarm Suppression: A single minor variance in one modality does not artificially escalate 
   the overall score if other dimensions show strictly normal baseline activity.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np

from src.fusion.evt_calibrator import EVTScoreCalibrator
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class MultiModalRiskFusion:
    """
    Unifies Time, Count, and Pattern anomaly scores into a single explainable risk score.
    
    Attributes:
        w_time: Modality weight for temporal anomalies (default 1.0).
        w_count: Modality weight for volumetric spikes (default 1.0).
        w_pattern: Modality weight for sequence/entity novelty (default 1.0).
    """

    def __init__(
        self,
        w_time: float = 1.0,
        w_count: float = 1.0,
        w_pattern: float = 1.0
    ):
        self.w_time = float(w_time)
        self.w_count = float(w_count)
        self.w_pattern = float(w_pattern)

        self.calibrator_time = EVTScoreCalibrator(threshold_quantile=0.95)
        self.calibrator_count = EVTScoreCalibrator(threshold_quantile=0.95)
        self.calibrator_pattern = EVTScoreCalibrator(threshold_quantile=0.95)

        self.is_fitted: bool = False

    def fit_calibrators(
        self,
        train_time_scores: np.ndarray,
        train_count_scores: np.ndarray,
        train_pattern_scores: np.ndarray
    ) -> "MultiModalRiskFusion":
        """
        Fits Extreme Value Theory GPD calibrators on historical baseline scores.
        """
        logger.info("Fitting EVT GPD calibrators across Time, Count, and Pattern baseline distributions...")
        self.calibrator_time.fit(train_time_scores)
        self.calibrator_count.fit(train_count_scores)
        self.calibrator_pattern.fit(train_pattern_scores)
        self.is_fitted = True
        return self

    def fuse(
        self,
        raw_time: float,
        raw_count: float,
        raw_pattern: float,
        method: str = "evt_probabilistic_or"
    ) -> Tuple[float, Dict[str, float]]:
        """
        Calibrates and fuses the three modality scores.
        
        Args:
            raw_time: Raw score from Sub-Detector 1.
            raw_count: Raw score from Sub-Detector 2.
            raw_pattern: Raw score from Sub-Detector 3.
            method: 'evt_probabilistic_or' (proposed), 'mean', or 'max' (for ablations).
            
        Returns:
            Tuple of:
            - Unified risk score R(u, t) in [0, 1]
            - Dictionary of calibrated individual channel severities {'time': c_t, 'count': c_c, 'pattern': c_p}
        """
        # Calibrate raw scores into uniform tail severity [0, 1]
        c_time = self.calibrator_time.calibrate(raw_time) if self.is_fitted else raw_time
        c_count = self.calibrator_count.calibrate(raw_count) if self.is_fitted else raw_count
        c_pattern = self.calibrator_pattern.calibrate(raw_pattern) if self.is_fitted else raw_pattern

        calibrated_dict = {
            "time": round(float(c_time), 4),
            "count": round(float(c_count), 4),
            "pattern": round(float(c_pattern), 4)
        }

        if method == "evt_probabilistic_or":
            # Proposed formulation: 1 - prod(1 - w_k * c_k)
            term_time = 1.0 - min(1.0, self.w_time * c_time)
            term_count = 1.0 - min(1.0, self.w_count * c_count)
            term_pattern = 1.0 - min(1.0, self.w_pattern * c_pattern)
            unified_risk = 1.0 - (term_time * term_count * term_pattern)

        elif method == "mean":
            # Ablation baseline: arithmetic average
            unified_risk = (c_time + c_count + c_pattern) / 3.0

        elif method == "max":
            # Ablation baseline: max operator
            unified_risk = max(c_time, c_count, c_pattern)

        else:
            raise ValueError(f"Unknown fusion method: '{method}'. Choose 'evt_probabilistic_or', 'mean', or 'max'.")

        unified_risk = float(np.clip(unified_risk, 0.0, 1.0))
        return unified_risk, calibrated_dict

    def fuse_batch(
        self,
        time_scores: np.ndarray,
        count_scores: np.ndarray,
        pattern_scores: np.ndarray,
        method: str = "evt_probabilistic_or"
    ) -> np.ndarray:
        """
        Batch calibration and fusion across arrays of scores.
        """
        c_time = self.calibrator_time.calibrate_array(time_scores) if self.is_fitted else np.clip(time_scores, 0.0, 1.0)
        c_count = self.calibrator_count.calibrate_array(count_scores) if self.is_fitted else np.clip(count_scores, 0.0, 1.0)
        c_pattern = self.calibrator_pattern.calibrate_array(pattern_scores) if self.is_fitted else np.clip(pattern_scores, 0.0, 1.0)

        if method == "evt_probabilistic_or":
            term_time = 1.0 - np.clip(self.w_time * c_time, 0.0, 1.0)
            term_count = 1.0 - np.clip(self.w_count * c_count, 0.0, 1.0)
            term_pattern = 1.0 - np.clip(self.w_pattern * c_pattern, 0.0, 1.0)
            fused = 1.0 - (term_time * term_count * term_pattern)
        elif method == "mean":
            fused = (c_time + c_count + c_pattern) / 3.0
        elif method == "max":
            fused = np.maximum(np.maximum(c_time, c_count), c_pattern)
        else:
            raise ValueError(f"Unknown fusion method: '{method}'")

        return np.clip(fused, 0.0, 1.0)
