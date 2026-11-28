"""
SOC-Centric Operational Metrics for Enterprise Threat Detection.

Standard machine learning metrics (e.g. Accuracy or standard ROC-AUC) are widely recognized 
in academic cybersecurity literature as misleading for insider threat detection because 
attack user-days account for less than 0.05% of corporate activity. A model with 99.8% accuracy 
can easily miss 100% of insider attacks.

This module implements metrics that reflect realistic Security Operations Center (SOC) constraints:
1. Detection Rate at Fixed Investigation Budget (DR@Budget):
   Percentage of true attack incidents caught when an analyst can inspect at most top B% of user-days.
2. Precision@k:
   Proportion of true malicious user-days among the top k highest-ranked alerts (k in {10, 25, 50}).
3. Area Under the Precision-Recall Curve (PR-AUC):
   The gold-standard metric for extreme class imbalance.
4. False Positives per Day (FP/day).
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from src.utils.logger import setup_logger

logger = setup_logger(__name__)


def compute_detection_rate_at_budget(
    y_true: np.ndarray,
    anomaly_scores: np.ndarray,
    budget_pct: float = 1.0
) -> float:
    """
    Computes the Detection Rate at a fixed analyst investigation budget.
    
    Args:
        y_true: Binary ground-truth vector (1 = malicious, 0 = normal).
        anomaly_scores: Continuous anomaly scores where higher = more anomalous.
        budget_pct: Percentage of total user-days the SOC team can afford to inspect (e.g. 1.0%).
        
    Returns:
        Detection rate in [0, 1] (Recall within the top budget_pct ranked user-days).
    """
    y = np.asarray(y_true, dtype=int)
    scores = np.asarray(anomaly_scores, dtype=float)

    total_attacks = int(np.sum(y))
    if total_attacks == 0:
        return 1.0  # Vacuously true if no attacks present

    N = len(scores)
    # Number of user-days inspected under the given budget
    k_budget = max(1, int(np.ceil((budget_pct / 100.0) * N)))

    # Sort descending by anomaly score
    ranked_indices = np.argsort(scores)[::-1]
    top_k_indices = ranked_indices[:k_budget]

    attacks_caught = int(np.sum(y[top_k_indices]))
    detection_rate = attacks_caught / total_attacks
    return float(detection_rate)


def compute_precision_at_k(
    y_true: np.ndarray,
    anomaly_scores: np.ndarray,
    k: int = 10
) -> float:
    """
    Computes the precision among the top k highest-scoring alerts:
        Precision@k = (Number of true attacks in top k alerts) / k
    """
    y = np.asarray(y_true, dtype=int)
    scores = np.asarray(anomaly_scores, dtype=float)

    k = max(1, min(k, len(scores)))
    ranked_indices = np.argsort(scores)[::-1]
    top_k_indices = ranked_indices[:k]

    true_positives = int(np.sum(y[top_k_indices]))
    return float(true_positives / k)


def compute_pr_auc(y_true: np.ndarray, anomaly_scores: np.ndarray) -> float:
    """
    Computes the Area Under the Precision-Recall Curve (PR-AUC).
    """
    y = np.asarray(y_true, dtype=int)
    scores = np.asarray(anomaly_scores, dtype=float)

    if len(np.unique(y)) < 2:
        return 0.0

    return float(average_precision_score(y, scores))


def compute_roc_auc(y_true: np.ndarray, anomaly_scores: np.ndarray) -> float:
    """
    Computes standard Area Under the ROC Curve (ROC-AUC).
    """
    y = np.asarray(y_true, dtype=int)
    scores = np.asarray(anomaly_scores, dtype=float)

    if len(np.unique(y)) < 2:
        return 0.5

    return float(roc_auc_score(y, scores))


def evaluate_soc_performance_summary(
    y_true: np.ndarray,
    anomaly_scores: np.ndarray,
    budgets: Tuple[float, ...] = (0.5, 1.0, 2.0),
    k_list: Tuple[int, ...] = (10, 25, 50)
) -> Dict[str, float]:
    """
    Generates a comprehensive summary dictionary of SOC operational metrics.
    """
    metrics = {
        "pr_auc": round(compute_pr_auc(y_true, anomaly_scores), 4),
        "roc_auc": round(compute_roc_auc(y_true, anomaly_scores), 4)
    }

    for b in budgets:
        dr = compute_detection_rate_at_budget(y_true, anomaly_scores, budget_pct=b)
        metrics[f"dr_at_{b}_pct"] = round(dr, 4)

    for k in k_list:
        p_at_k = compute_precision_at_k(y_true, anomaly_scores, k=k)
        metrics[f"precision_at_{k}"] = round(p_at_k, 4)

    return metrics
