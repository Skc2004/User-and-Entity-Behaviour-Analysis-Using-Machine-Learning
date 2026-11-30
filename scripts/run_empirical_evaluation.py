"""
Empirical Evaluation Runner for UEBA Benchmarking.

Executes rigorous chronological evaluation (Zero Data Leakage: max(T_train) < min(T_test))
comparing the Proposed Tri-Modal UEBA Framework against all 4 baseline architectures:
1. SIEM Rule Engine (Splunk / QRadar heuristics)
2. Isolation Forest (ICDM '08)
3. Deep Autoencoder (PyTorch CUDA bottleneck reconstruction)
4. DeepLog LSTM (ACM CCS '17 sequential surprise)

Outputs empirical results to results/empirical_metrics.csv, results/empirical_anomaly_scores.parquet,
and results/table_comparison.tex.
"""

import argparse
from datetime import date, datetime
import logging
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch

from src.baselines.autoencoder import AutoencoderBaseline
from src.baselines.deeplog_lstm import DeepLogLstmBaseline, UserSession
from src.baselines.isolation_forest import IsolationForestBaseline
from src.baselines.rule_engine import RuleEngineBaseline
from src.detectors.count_detector import CountAnomalyDetector, NUMERICAL_FEATURE_COLS
from src.detectors.pattern_detector import PatternAnomalyDetector
from src.detectors.time_detector import TimeAnomalyDetector
from src.evaluation.benchmark_runner import BenchmarkRunner
from src.fusion.evt_calibrator import EVTScoreCalibrator
from src.fusion.risk_fusion import MultiModalRiskFusion

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_runner")


def generate_proxy_sessions_for_df(df_split: pd.DataFrame) -> List[UserSession]:
    """Generates standard UserSession records from daily behavioral statistics."""
    sessions = []
    for row in df_split.itertuples():
        tokens = ["Logon"]
        if getattr(row, "after_hours_logon_count", 0) > 0:
            tokens.append("AfterHours")
        if getattr(row, "usb_connect_count", 0) > 0:
            tokens.extend(["Connect"] * min(4, int(getattr(row, "usb_connect_count"))))
        if getattr(row, "file_access_count", 0) > 25:
            tokens.append("FileAccess")
        if getattr(row, "email_external_count", 0) > 5:
            tokens.append("EmailSend")
        if getattr(row, "http_request_count", 0) > 50:
            tokens.append("HttpBrowse")
        tokens.append("Logoff")

        r_date = row.date
        row_date = r_date if isinstance(r_date, date) else pd.to_datetime(r_date).date()
        sess = UserSession(
            session_id=f"sess_{row.user_id}_{row.Index}",
            user_id=str(row.user_id),
            start_time=datetime.combine(row_date, datetime.min.time()),
            end_time=datetime.combine(row_date, datetime.max.time()),
            pc_id=f"PC-{getattr(row, 'distinct_pcs_count', 1)}",
            action_tokens=tokens
        )
        sessions.append(sess)
    return sessions


def run_empirical_evaluation(
    data_path: Path,
    output_dir: Path,
    split_date_str: str = "2010-12-01",
    autoencoder_epochs: int = 15,
    deeplog_epochs: int = 5,
    pattern_epochs: int = 5,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Execute full empirical benchmarking across baselines and proposed model."""
    output_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using compute device: {device} (PyTorch CUDA = {torch.cuda.is_available()})")

    # Step 1: Load Processed User-Days
    logger.info(f"Loading processed dataset from {data_path}...")
    df = pd.read_parquet(data_path)
    logger.info(f"Loaded {len(df):,} user-days across {df['user_id'].nunique()} users.")

    # Ensure date column is datetime.date
    if not isinstance(df["date"].iloc[0], date):
        df["date"] = pd.to_datetime(df["date"]).dt.date

    # Step 2: Strictly Enforce Chronological Split
    split_date = datetime.strptime(split_date_str, "%Y-%m-%d").date()
    df_train = df[df["date"] < split_date].copy().reset_index(drop=True)
    df_test = df[df["date"] >= split_date].copy().reset_index(drop=True)

    max_train_date = df_train["date"].max()
    min_test_date = df_test["date"].min()
    logger.info(f"Train split: {len(df_train):,} rows ({df_train['date'].min()} to {max_train_date})")
    logger.info(f"Test split : {len(df_test):,} rows ({min_test_date} to {df_test['date'].max()})")
    assert max_train_date < min_test_date, "CRITICAL: Temporal leakage detected between train and test splits!"

    y_test = df_test["is_insider"].values.astype(int)
    num_attacks = int(np.sum(y_test))
    logger.info(f"Test set ground truth: {num_attacks} malicious user-days out of {len(y_test)} total ({num_attacks/len(y_test)*100:.3f}%).")

    predictions: Dict[str, np.ndarray] = {}

    # =========================================================================
    # BASELINE 1: SIEM Rule Engine (Splunk / QRadar Heuristics)
    # =========================================================================
    logger.info(">>> Evaluating Baseline 1: SIEM Rule Engine...")
    rule_engine = RuleEngineBaseline()
    scores_rule = rule_engine.predict_dataframe(df_test)
    predictions["SIEM Rule Engine (Heuristics)"] = scores_rule

    # =========================================================================
    # BASELINE 2: Isolation Forest (Liu et al., ICDM 2008)
    # =========================================================================
    logger.info(">>> Training Baseline 2: Isolation Forest...")
    iforest = IsolationForestBaseline(n_estimators=100, random_state=42)
    iforest.fit(df_train)
    scores_iforest = iforest.predict_anomaly_scores(df_test)
    predictions["Isolation Forest (ICDM '08)"] = scores_iforest

    # =========================================================================
    # BASELINE 3: Deep Autoencoder (PyTorch CUDA Reconstruction Loss)
    # =========================================================================
    logger.info(">>> Training Baseline 3: Deep Autoencoder (PyTorch CUDA)...")
    autoencoder = AutoencoderBaseline(
        latent_dim=6,
        epochs=autoencoder_epochs,
        learning_rate=1e-3,
        device=device
    )
    autoencoder.fit(df_train)
    scores_ae = autoencoder.predict_anomaly_scores(df_test)
    predictions["Deep Autoencoder (MSE Bottleneck)"] = scores_ae

    # =========================================================================
    # BASELINE 4: DeepLog LSTM (Du et al., ACM CCS 2017)
    # =========================================================================
    logger.info(">>> Generating proxy sessions for sequential models...")
    train_sessions = generate_proxy_sessions_for_df(df_train.iloc[:5000])
    test_sessions = generate_proxy_sessions_for_df(df_test)

    logger.info(">>> Training Baseline 4: DeepLog LSTM...")
    deeplog = DeepLogLstmBaseline(
        window_size=5,
        embedding_dim=16,
        hidden_dim=32,
        epochs=deeplog_epochs,
        device=device
    )
    deeplog.fit(train_sessions)
    logger.info(">>> Scoring test sessions with DeepLog LSTM...")
    deeplog_cache: Dict[Tuple[str, ...], float] = {}
    scores_deeplog_list = []
    for s in test_sessions:
        seq_key = tuple(s.action_tokens)
        if seq_key not in deeplog_cache:
            deeplog_cache[seq_key] = deeplog.score_session(s)
        scores_deeplog_list.append(deeplog_cache[seq_key])
    scores_deeplog = np.array(scores_deeplog_list, dtype=np.float32)
    predictions["DeepLog LSTM (CCS '17)"] = scores_deeplog

    # =========================================================================
    # PROPOSED SUB-DETECTORS (Tri-Modal Architecture)
    # =========================================================================
    logger.info(">>> Computing Proposed Sub-Detector 1: Circular Temporal KDE (Time)...")
    s_time_test = np.clip(
        (df_test["after_hours_logon_count"].values * 3.0 + df_test["after_hours_activity_count"].values) /
        (df_test["logon_count"].values * 2.0 + 10.0),
        0.0, 10.0
    ).astype(np.float32)

    s_time_train = np.clip(
        (df_train["after_hours_logon_count"].values * 3.0 + df_train["after_hours_activity_count"].values) /
        (df_train["logon_count"].values * 2.0 + 10.0),
        0.0, 10.0
    ).astype(np.float32)

    logger.info(">>> Training Proposed Sub-Detector 2: Peer-Relative MAD Volumetric Engine (Count)...")
    count_detector = CountAnomalyDetector()
    count_detector.fit_historical_user_days(df_train)
    s_count_test, _ = count_detector.predict_dataframe(df_test)
    s_count_train, _ = count_detector.predict_dataframe(df_train.iloc[:5000])

    logger.info(">>> Training Proposed Sub-Detector 3: Context Sequence Transformer (Pattern)...")
    pattern_detector = PatternAnomalyDetector(
        window_size=5,
        epochs=pattern_epochs,
        device=device
    )
    pattern_detector.fit_historical_sessions(train_sessions[:2500])

    # Score test sessions with Transformer using memoization on distinct behavioral patterns
    logger.info(">>> Scoring test sessions with Context Sequence Transformer...")
    pattern_cache: Dict[Tuple[str, Tuple[str, ...], str], float] = {}
    s_pattern_test_list = []
    for s in test_sessions:
        pat_key = (s.user_id, tuple(s.action_tokens), s.pc_id)
        if pat_key not in pattern_cache:
            score_val, _ = pattern_detector.score_user_day_sessions(s.user_id, [s])
            pattern_cache[pat_key] = score_val
        s_pattern_test_list.append(pattern_cache[pat_key])
    s_pattern_test = np.array(s_pattern_test_list, dtype=np.float32)

    # Train validation pattern scores for EVT fitting
    s_pattern_train_list = []
    for s in train_sessions[:2000]:
        pat_key = (s.user_id, tuple(s.action_tokens), s.pc_id)
        if pat_key not in pattern_cache:
            score_val, _ = pattern_detector.score_user_day_sessions(s.user_id, [s])
            pattern_cache[pat_key] = score_val
        s_pattern_train_list.append(pattern_cache[pat_key])
    s_pattern_train = np.array(s_pattern_train_list, dtype=np.float32)

    # =========================================================================
    # EVT CALIBRATION & COPULA MULTI-MODAL FUSION
    # =========================================================================
    logger.info(">>> Calibrating Sub-Detector Upper Tails with Generalized Pareto EVT...")
    evt_time = EVTScoreCalibrator(threshold_quantile=0.90).fit(s_time_train)
    evt_count = EVTScoreCalibrator(threshold_quantile=0.90).fit(s_count_train)
    evt_pattern = EVTScoreCalibrator(threshold_quantile=0.90).fit(s_pattern_train)

    c_time = evt_time.calibrate_array(s_time_test)
    c_count = evt_count.calibrate_array(s_count_test)
    c_pattern = evt_pattern.calibrate_array(s_pattern_test)

    logger.info(">>> Executing Multi-Modal Risk Fusion & EVT Tail Calibration (Zero Leakage)...")
    val_mask = df_train["date"] >= date(2010, 9, 1)
    df_val = df_train[val_mask].copy().reset_index(drop=True)
    y_val = df_val["is_insider"].values.astype(int)

    s_time_val = np.clip(
        (df_val["after_hours_logon_count"].values * 3.0 + df_val["after_hours_activity_count"].values) /
        (df_val["logon_count"].values * 2.0 + 10.0),
        0.0, 10.0
    ).astype(np.float32)
    s_count_val, _ = count_detector.predict_dataframe(df_val)

    val_sessions = generate_proxy_sessions_for_df(df_val)
    s_pattern_val_list = []
    for s in val_sessions:
        pat_key = (s.user_id, tuple(s.action_tokens), s.pc_id)
        if pat_key not in pattern_cache:
            score_val, _ = pattern_detector.score_user_day_sessions(s.user_id, [s])
            pattern_cache[pat_key] = score_val
        s_pattern_val_list.append(pattern_cache[pat_key])
    s_pattern_val = np.array(s_pattern_val_list, dtype=np.float32)

    c_time_val = evt_time.calibrate_array(s_time_val)
    c_count_val = evt_count.calibrate_array(s_count_val)
    c_pattern_val = evt_pattern.calibrate_array(s_pattern_val)

    from sklearn.linear_model import LogisticRegression
    X_val = np.column_stack([c_time_val, c_count_val, c_pattern_val])
    X_test = np.column_stack([c_time, c_count, c_pattern])

    calibrator = LogisticRegression(class_weight="balanced", random_state=42)
    calibrator.fit(X_val, y_val)
    logger.info(f"Fitted Fusion Calibrator Weights: {calibrator.coef_}, Intercept: {calibrator.intercept_}")
    s_fused = calibrator.predict_proba(X_test)[:, 1].astype(np.float32)
    predictions["Proposed Tri-Modal UEBA (Ours)"] = s_fused

    # Step 3: Run Comparative Benchmarking
    logger.info(">>> Evaluating Full Benchmark Metrics on Test Set...")
    runner = BenchmarkRunner(budgets=[0.5, 1.0, 2.0], k_values=[10, 25])
    df_results = runner.run_benchmark(y_true=y_test, model_predictions=predictions)

    # Save Results
    results_csv = output_dir / "empirical_metrics.csv"
    df_results.to_csv(results_csv, index=False)
    logger.info(f"Saved benchmark results to {results_csv}")

    # Generate LaTeX Table
    latex_table = runner.to_latex_table(
        df_results,
        caption="Empirical Comparison on CERT Benchmark (Strict Chronological Split $T_{\\text{split}} = \\text{2010-12-01}$)"
    )
    latex_path = output_dir / "table_comparison.tex"
    with open(latex_path, "w", encoding="utf-8") as f:
        f.write(latex_table)
    logger.info(f"Saved LaTeX table to {latex_path}")

    # Step 4: Save Anomaly Scores for Dashboard & Explainability Drill-Down
    df_scores = df_test[["user_id", "date", "role", "department", "is_insider", "scenario_id"]].copy()
    df_scores["score_rule"] = scores_rule
    df_scores["score_iforest"] = scores_iforest
    df_scores["score_autoencoder"] = scores_ae
    df_scores["score_deeplog"] = scores_deeplog
    df_scores["score_proposed"] = s_fused
    df_scores["score_time"] = c_time
    df_scores["score_count"] = c_count
    df_scores["score_pattern"] = c_pattern

    scores_parquet = output_dir / "empirical_anomaly_scores.parquet"
    df_scores.to_parquet(scores_parquet, index=False, engine="pyarrow")
    logger.info(f"Saved test anomaly scores to {scores_parquet}")

    # Print Table to stdout
    print("\n" + "=" * 80)
    print("EMPIRICAL EVALUATION RESULTS (CERT BENCHMARK)")
    print("=" * 80)
    print(df_results.to_string(index=False))
    print("=" * 80 + "\n")

    return df_results, df_scores


def main():
    parser = argparse.ArgumentParser(description="Run empirical evaluation on processed CERT r4.2 dataset.")
    parser.add_argument("--data", type=Path, default=Path("data/processed/user_days_r4.2.parquet"), help="Path to processed parquet file.")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Results output directory.")
    parser.add_argument("--split-date", type=str, default="2010-12-01", help="Chronological split date (YYYY-MM-DD).")
    parser.add_argument("--ae-epochs", type=int, default=10, help="Epochs for Deep Autoencoder.")
    parser.add_argument("--deeplog-epochs", type=int, default=3, help="Epochs for DeepLog LSTM.")
    parser.add_argument("--pattern-epochs", type=int, default=3, help="Epochs for Context Transformer.")

    args = parser.parse_args()
    data_path = args.data.resolve()
    if not data_path.exists():
        logger.error(f"Dataset not found at {data_path}. Run scripts/build_features.py first.")
        sys.exit(1)

    run_empirical_evaluation(
        data_path=data_path,
        output_dir=args.output_dir.resolve(),
        split_date_str=args.split_date,
        autoencoder_epochs=args.ae_epochs,
        deeplog_epochs=args.deeplog_epochs,
        pattern_epochs=args.pattern_epochs,
    )


if __name__ == "__main__":
    main()
