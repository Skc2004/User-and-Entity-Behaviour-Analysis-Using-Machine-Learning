"""
Sub-Detector 2: Robust Peer-Normalized Volumetric Anomaly Engine.

Mathematical Formulation:
Standard z-score standardization (x - mu) / sigma is heavily corrupted by outliers in training 
data because extreme values inflate both the empirical mean and standard deviation.
This module applies robust statistics via the Median Absolute Deviation (MAD):
    z_{u,t}^{(d)} = (v_{u,t}^{(d)} - median_u^{(d)}) / (1.4826 * MAD_u^{(d)} + epsilon)
where the factor 1.4826 ensures consistency with standard deviation for normal distributions.

To filter false positives caused by legitimate organization-wide surges (e.g., month-end payroll 
or IT patching cycles), we compute peer-group role baselines:
    z_{g(u),t}^{(d)} = (v_{u,t}^{(d)} - median_{g(u)}^{(d)}) / (1.4826 * MAD_{g(u)}^{(d)} + epsilon)

The Peer-Relative Excess Vector Delta_{u,t} combines individual and peer-group excess:
    Delta_{u,t}^{(d)} = max( 0, alpha * z_{u,t}^{(d)} + (1 - alpha) * z_{g(u),t}^{(d)} )

Ensembles a Peer-Relative Isolation Forest with peak channel spikes to output calibrated 
daily volumetric anomaly score s_count(u, t) in [0, 1] with root-cause channel attribution.
"""

from collections import defaultdict
import math
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.baselines.isolation_forest import NUMERICAL_FEATURE_COLS
from src.ingestion.ldap_parser import LdapDirectory
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


def compute_median_and_mad(values: np.ndarray, min_scale: float = 1.0) -> Tuple[float, float]:
    """
    Computes empirical median and normalized Median Absolute Deviation (MAD).
    For discrete count logs where >50% of values may be identical (e.g. 0 USB connects),
    MAD evaluates to 0. We enforce a minimum scale of 1.0 (the natural unit increment for counts)
    to prevent numerical explosion when dividing by near-zero deviations.
    """
    if len(values) == 0:
        return 0.0, 1.0
    med = float(np.median(values))
    abs_deviations = np.abs(values - med)
    mad = float(np.median(abs_deviations))
    norm_mad = max(min_scale, 1.4826 * mad)
    return med, norm_mad


class CountAnomalyDetector:
    """
    Robust volumetric anomaly detector with peer-group contextualization.
    
    Attributes:
        ldap_directory: Optional LdapDirectory for looking up user roles.
        alpha: Weight given to individual deviation vs peer-group deviation (default 0.6).
        beta: Weight given to multivariate Isolation Forest vs univariate peak spike (default 0.5).
        n_estimators: Trees in the peer-relative isolation ensemble.
    """

    def __init__(
        self,
        ldap_directory: Optional[LdapDirectory] = None,
        alpha: float = 0.6,
        beta: float = 0.5,
        n_estimators: int = 100,
        random_state: int = 42
    ):
        self.ldap_directory = ldap_directory
        self.alpha = alpha
        self.beta = beta
        self.feature_cols = NUMERICAL_FEATURE_COLS

        # User baselines: user_id -> feature_name -> (median, norm_mad)
        self._user_baselines: Dict[str, Dict[str, Tuple[float, float]]] = defaultdict(dict)
        # Peer-group baselines: role -> feature_name -> (median, norm_mad)
        self._role_baselines: Dict[str, Dict[str, Tuple[float, float]]] = defaultdict(dict)

        self.iso_forest = IsolationForest(
            n_estimators=n_estimators,
            max_samples="auto",
            contamination=0.01,
            random_state=random_state,
            n_jobs=-1
        )
        self._min_iso_score: float = 0.0
        self._max_iso_score: float = 1.0
        self.is_fitted: bool = False

    def fit_historical_user_days(self, train_df: pd.DataFrame) -> "CountAnomalyDetector":
        """
        Fits robust median/MAD baselines and trains the Peer-Relative Isolation Forest 
        strictly on historical baseline user-days.
        """
        logger.info("Fitting Count Anomaly Detector on %d historical user-days...", len(train_df))
        
        # Ensure all expected numerical columns exist
        df = train_df.copy()
        for col in self.feature_cols:
            if col not in df.columns:
                df[col] = 0

        # 1. Fit individual user baselines
        grouped_user = df.groupby("user_id")
        for user_id, group in grouped_user:
            for col in self.feature_cols:
                vals = group[col].to_numpy(dtype=np.float64)
                self._user_baselines[user_id][col] = compute_median_and_mad(vals)

        # 2. Fit peer-group role baselines
        role_col = "role" if "role" in df.columns else None
        if role_col:
            grouped_role = df.groupby(role_col)
            for role, group in grouped_role:
                for col in self.feature_cols:
                    vals = group[col].to_numpy(dtype=np.float64)
                    self._role_baselines[role][col] = compute_median_and_mad(vals)

        # 3. Compute training peer-relative excess vectors to fit the Isolation Forest
        X_excess = self._compute_excess_matrix(df)
        self.iso_forest.fit(X_excess)

        raw_scores = -self.iso_forest.decision_function(X_excess)
        self._min_iso_score = float(np.min(raw_scores))
        self._max_iso_score = float(np.percentile(raw_scores, 99.5))
        self.is_fitted = True

        logger.info(
            "Count Anomaly Detector fitted: %d users, %d roles, Isolation range=[%.4f, %.4f].",
            len(self._user_baselines),
            len(self._role_baselines),
            self._min_iso_score,
            self._max_iso_score
        )
        return self

    def _compute_excess_vector(self, row: pd.Series) -> np.ndarray:
        """
        Computes the relative volumetric excess vector Delta_{u,t} in R^D for a single user-day.
        """
        user_id = str(row.get("user_id", "Unknown"))
        role = str(row.get("role", "Unknown"))

        # Fallback to LDAP directory if role is not present in row
        if role == "Unknown" and self.ldap_directory and "date" in row:
            dt = pd.to_datetime(row["date"]).to_pydatetime()
            rec = self.ldap_directory.get_user_record(user_id, dt)
            if rec:
                role = rec.role

        user_profile = self._user_baselines.get(user_id, {})
        role_profile = self._role_baselines.get(role, {})

        excess_vals = []
        for col in self.feature_cols:
            val = float(row.get(col, 0.0))

            # Role z-score
            if col in role_profile:
                r_med, r_mad = role_profile[col]
                z_role = (val - r_med) / r_mad
            else:
                z_role = 0.0

            # User z-score: if user has no personal history (cold-start), fall back to role baseline
            if col in user_profile:
                u_med, u_mad = user_profile[col]
                z_user = (val - u_med) / u_mad
            else:
                z_user = z_role

            # Blend individual and role excess (only positive deviations indicate volumetric exfiltration)
            blended_excess = self.alpha * z_user + (1.0 - self.alpha) * z_role
            excess_vals.append(max(0.0, blended_excess))

        return np.array(excess_vals, dtype=np.float32)

    def _compute_excess_matrix(self, df: pd.DataFrame) -> np.ndarray:
        """Vectorized extraction of relative excess matrix across a DataFrame."""
        matrix = [self._compute_excess_vector(row._asdict()) for row in df.itertuples()]
        return np.array(matrix, dtype=np.float32)

    def score_user_day(self, row: pd.Series) -> Tuple[float, Dict[str, float]]:
        """
        Scores a single user-day row.
        
        Returns:
            Tuple of:
            - Normalized volumetric anomaly score s_count in [0, 1]
            - Feature attribution dictionary mapping feature names to percentage contribution (sums to 1.0)
        """
        if not self.is_fitted:
            raise RuntimeError("CountAnomalyDetector must be fitted on historical data before calling score.")

        excess_vec = self._compute_excess_vector(row)

        # 1. Multivariate Isolation Forest score
        raw_iso = -float(self.iso_forest.decision_function(excess_vec.reshape(1, -1))[0])
        denom = max(1e-6, self._max_iso_score - self._min_iso_score)
        norm_iso = float(np.clip((raw_iso - self._min_iso_score) / denom, 0.0, 1.0))

        # 2. Maximum single-channel spike score via soft sigmoid scaling
        max_spike = float(np.max(excess_vec))
        # Logistic saturation: Maps spike z-scores (0 to 10+) smoothly into [0, 1]
        norm_spike = float(2.0 * (1.0 / (1.0 + math.exp(-max_spike / 3.0)) - 0.5))
        norm_spike = max(0.0, min(1.0, norm_spike))

        # Composite score
        final_score = self.beta * norm_iso + (1.0 - self.beta) * norm_spike
        final_score = float(np.clip(final_score, 0.0, 1.0))

        # 3. Root-cause feature attribution vector
        sum_excess = float(np.sum(excess_vec))
        if sum_excess > 1e-6:
            attribution = {
                col: round(float(excess_vec[idx] / sum_excess), 4)
                for idx, col in enumerate(self.feature_cols)
                if excess_vec[idx] > 0.0
            }
        else:
            attribution = {}

        return final_score, attribution

    def predict_dataframe(self, df: pd.DataFrame) -> Tuple[np.ndarray, List[Dict[str, float]]]:
        """
        High-throughput batch evaluation of an entire DataFrame of user-days.
        """
        if not self.is_fitted:
            raise RuntimeError("CountAnomalyDetector must be fitted on historical data before calling score.")

        excess_list = [self._compute_excess_vector(row._asdict()) for row in df.itertuples()]
        excess_matrix = np.array(excess_list, dtype=np.float32)

        raw_iso = -self.iso_forest.decision_function(excess_matrix)
        denom = max(1e-6, self._max_iso_score - self._min_iso_score)
        norm_iso = np.clip((raw_iso - self._min_iso_score) / denom, 0.0, 1.0)

        max_spike = np.max(excess_matrix, axis=1)
        norm_spike = 2.0 * (1.0 / (1.0 + np.exp(-max_spike / 3.0)) - 0.5)
        norm_spike = np.clip(norm_spike, 0.0, 1.0)

        final_scores = np.clip(self.beta * norm_iso + (1.0 - self.beta) * norm_spike, 0.0, 1.0).astype(np.float32)
        return final_scores, []
