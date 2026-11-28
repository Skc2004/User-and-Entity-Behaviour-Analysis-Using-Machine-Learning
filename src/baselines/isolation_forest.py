"""
Unsupervised Isolation Forest Baseline (Liu, Ting & Zhou, IEEE ICDM 2008).

The most widely adopted classical machine-learning anomaly detector in cybersecurity.
Isolates anomalous user-day feature vectors by randomly sub-sampling and partitioning feature 
space. Outliers require significantly fewer recursive splits to isolate than normal instances.
"""

from typing import List, Optional
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.utils.logger import setup_logger

logger = setup_logger(__name__)

NUMERICAL_FEATURE_COLS = [
    "logon_count",
    "logoff_count",
    "after_hours_logon_count",
    "after_hours_activity_count",
    "usb_connect_count",
    "usb_disconnect_count",
    "file_access_count",
    "email_internal_count",
    "email_external_count",
    "email_attachment_count",
    "email_total_bytes",
    "http_request_count",
    "unique_pcs_used",
    "unique_usb_devices"
]


class IsolationForestBaseline:
    """
    Isolation Forest anomaly detector fitted on historical enterprise user-days.
    
    Attributes:
        n_estimators: Number of isolation trees (default 100).
        max_samples: Number of samples drawn to train each base estimator.
        contamination: Estimated proportion of outliers (default 0.01 for rare threats).
        random_state: Seed for reproducibility.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_samples: int = 256,
        contamination: float = 0.01,
        random_state: int = 42
    ):
        self.model = IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1
        )
        self.feature_cols = NUMERICAL_FEATURE_COLS
        self._min_score: float = 0.0
        self._max_score: float = 1.0
        self.is_fitted: bool = False

    def _extract_feature_matrix(self, df: pd.DataFrame) -> np.ndarray:
        """Extracts and verifies required numerical feature columns."""
        for col in self.feature_cols:
            if col not in df.columns:
                df[col] = 0
        return df[self.feature_cols].fillna(0).to_numpy(dtype=np.float32)

    def fit(self, train_df: pd.DataFrame) -> "IsolationForestBaseline":
        """
        Fits Isolation Forest strictly on historical training user-days.
        Zero labels used (unsupervised).
        """
        X_train = self._extract_feature_matrix(train_df)
        logger.info("Fitting Isolation Forest on %d training user-days (D=%d)...", X_train.shape[0], X_train.shape[1])
        
        self.model.fit(X_train)
        
        # IsolationForest decision_function outputs negative values for outliers,
        # positive for inliers. We invert it so higher = more anomalous:
        # raw_anomaly_score = -decision_function(X)
        raw_scores = -self.model.decision_function(X_train)
        self._min_score = float(np.min(raw_scores))
        self._max_score = float(np.max(raw_scores))
        self.is_fitted = True

        logger.info("Isolation Forest fitted: Baseline score range=[%.4f, %.4f].", self._min_score, self._max_score)
        return self

    def predict_anomaly_scores(self, df: pd.DataFrame) -> np.ndarray:
        """
        Computes normalized anomaly scores in [0, 1] where higher = more anomalous.
        """
        if not self.is_fitted:
            raise RuntimeError("IsolationForestBaseline must be fitted on historical data before calling predict.")

        X = self._extract_feature_matrix(df)
        raw_scores = -self.model.decision_function(X)

        # Min-max scaling bounded to [0, 1] relative to training baseline
        denom = max(1e-6, self._max_score - self._min_score)
        norm_scores = (raw_scores - self._min_score) / denom
        return np.clip(norm_scores, 0.0, 1.0).astype(np.float32)
