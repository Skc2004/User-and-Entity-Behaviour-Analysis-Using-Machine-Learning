"""
Extreme Value Theory (EVT) Peaks-Over-Threshold (POT) Anomaly Calibrator.

Mathematical Formulation:
Standard anomaly detector scores across heterogeneous modalities (Time, Count, Pattern) have 
drastically different distributions, variances, and scale bounds.
Naive weighted averages are statistically invalid because higher-variance channels unfairly 
dominate the fused score.

According to the Pickands-Balkema-de Haan theorem in Extreme Value Theory (EVT), values 
exceeding a sufficiently high threshold t asymptotically follow a Generalized Pareto Distribution (GPD):
    P( S - t > y | S > t ) = ( 1 + (xi * y) / sigma )^(-1 / xi)
where:
    - t: High empirical percentile threshold (e.g., 95th percentile of normal baseline scores)
    - xi: Shape parameter (tail index, fitted via maximum likelihood)
    - sigma > 0: Scale parameter

For any incoming score s:
    If s <= t: Calibrated tail severity is low (within nominal baseline bounds).
    If s > t:  Tail exceedance probability is:
        P_tail(s) = (N_excess / N_total) * ( 1 + (xi * (s - t)) / sigma )^(-1 / xi)
        Calibrated Severity c(s) = 1 - P_tail(s) in [0, 1]

This maps all sub-detector scores to uniform tail-risk probabilities with rigorous statistical meaning.
"""

import math
from typing import Optional, Tuple
import numpy as np
import scipy.stats as stats

from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class EVTScoreCalibrator:
    """
    Fits a Generalized Pareto Distribution (GPD) on the upper tail of baseline anomaly scores.
    
    Attributes:
        threshold_quantile: Quantile defining the tail boundary t (default 0.95).
    """

    def __init__(self, threshold_quantile: float = 0.95):
        self.threshold_quantile = threshold_quantile
        self.threshold: float = 0.0
        self.xi: float = 0.0      # GPD shape parameter
        self.sigma: float = 1.0   # GPD scale parameter
        self.p_excess: float = 0.05
        self.is_fitted: bool = False

    def fit(self, baseline_scores: np.ndarray) -> "EVTScoreCalibrator":
        """
        Fits GPD parameters (xi, sigma) on upper-tail exceedances from historical baseline scores.
        """
        scores = np.asarray(baseline_scores, dtype=np.float64)
        scores = scores[~np.isnan(scores)]
        if len(scores) < 20:
            logger.warning("Fewer than 20 scores provided to EVT fit. Using empirical percentile scaling.")
            self.threshold = float(np.percentile(scores, self.threshold_quantile * 100)) if len(scores) > 0 else 0.5
            self.is_fitted = True
            return self

        # Determine upper-tail threshold t
        self.threshold = float(np.percentile(scores, self.threshold_quantile * 100))
        excesses = scores[scores > self.threshold] - self.threshold
        self.p_excess = len(excesses) / len(scores)

        if len(excesses) < 5 or np.all(excesses == 0):
            # Fallback if tail has zero variance
            self.xi = 0.0
            self.sigma = max(1e-4, float(np.std(scores)))
        else:
            try:
                # Fit GPD via maximum likelihood using scipy.stats.genpareto
                # In scipy, genpareto parameterization: c = xi, scale = sigma, loc = 0
                c_fit, loc_fit, scale_fit = stats.genpareto.fit(excesses, floc=0.0)
                self.xi = float(c_fit)
                self.sigma = max(1e-4, float(scale_fit))
            except Exception as e:
                logger.debug("Scipy GPD fitting encountered: %s. Using moments estimator.", e)
                # Method of moments fallback for GPD
                m_ex = float(np.mean(excesses))
                v_ex = float(np.var(excesses))
                if v_ex > 0:
                    self.xi = 0.5 * (1.0 - (m_ex ** 2) / v_ex)
                    self.sigma = max(1e-4, 0.5 * m_ex * ((m_ex ** 2) / v_ex + 1.0))
                else:
                    self.xi = 0.0
                    self.sigma = max(1e-4, m_ex)

        self.is_fitted = True
        logger.debug(
            "EVT GPD fitted: threshold=%.4f (q=%.2f), xi=%.4f, sigma=%.4f, p_excess=%.4f",
            self.threshold, self.threshold_quantile, self.xi, self.sigma, self.p_excess
        )
        return self

    def calibrate(self, score: float) -> float:
        """
        Calibrates raw sub-detector score into normalized tail severity in [0, 1].
        """
        if not self.is_fitted:
            return float(np.clip(score, 0.0, 1.0))

        s = float(score)
        if s <= self.threshold:
            # Below the tail threshold: linear ramp from 0 to threshold_quantile
            denom = max(1e-6, self.threshold)
            return float(np.clip((s / denom) * self.threshold_quantile, 0.0, self.threshold_quantile))

        # Value exceeds threshold t: evaluate GPD survival function (tail exceedance probability)
        y = s - self.threshold
        if abs(self.xi) < 1e-4:
            # Exponential distribution limit as xi -> 0
            p_tail_given_excess = math.exp(-y / self.sigma)
        elif self.xi > 0:
            # Heavy-tailed (Frechet domain)
            p_tail_given_excess = math.pow(1.0 + (self.xi * y) / self.sigma, -1.0 / self.xi)
        else:
            # Finite upper-bound domain (xi < 0)
            base = 1.0 + (self.xi * y) / self.sigma
            p_tail_given_excess = math.pow(max(0.0, base), -1.0 / self.xi) if base > 0 else 0.0

        p_unconditional_tail = self.p_excess * p_tail_given_excess
        # Calibrated severity = 1 - P_tail (so rarer events approach 1.0)
        calibrated_severity = 1.0 - p_unconditional_tail
        return float(np.clip(calibrated_severity, 0.0, 1.0))

    def calibrate_array(self, scores: np.ndarray) -> np.ndarray:
        """Vectorized high-performance calibration across an array of scores."""
        if not self.is_fitted:
            return np.clip(scores, 0.0, 1.0).astype(np.float32)

        arr = np.asarray(scores, dtype=np.float64)
        out = np.zeros_like(arr, dtype=np.float32)

        # Mask for below-threshold
        below_mask = arr <= self.threshold
        denom = max(1e-6, self.threshold)
        out[below_mask] = np.clip((arr[below_mask] / denom) * self.threshold_quantile, 0.0, self.threshold_quantile)

        # Above-threshold
        above_mask = ~below_mask
        if np.any(above_mask):
            y = arr[above_mask] - self.threshold
            if abs(self.xi) < 1e-4:
                p_tail = np.exp(-y / self.sigma)
            elif self.xi > 0:
                p_tail = np.power(1.0 + (self.xi * y) / self.sigma, -1.0 / self.xi)
            else:
                base = np.maximum(0.0, 1.0 + (self.xi * y) / self.sigma)
                p_tail = np.power(base, -1.0 / self.xi)
            
            p_uncond = self.p_excess * p_tail
            out[above_mask] = np.clip(1.0 - p_uncond, 0.0, 1.0)

        return out
