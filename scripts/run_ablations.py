"""
Scientific Ablation Experiments & Statistical Significance Testing.

Runs modular ablations to quantify the marginal performance contribution of each
core architectural component:
1. Sub-detector ablations (Time-only, Count-only, Pattern-only, Pairwise).
2. Normalization / Calibration ablation (With EVT GPD vs. Simple Average).
3. Statistical hypothesis testing: Wilcoxon signed-rank test across insider attack episodes.

Outputs results to results/ablation_metrics.csv and results/table_ablation.tex.
"""

import argparse
import logging
from pathlib import Path
import sys
from typing import Dict, List, Tuple

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.evaluation.ablation_suite import AblationSuite
from src.evaluation.metrics import evaluate_soc_performance_summary

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ablations")


def run_ablations(
    scores_path: Path,
    output_dir: Path,
) -> pd.DataFrame:
    """Run full ablation study on saved anomaly scores."""
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Loading anomaly scores from {scores_path}...")
    df = pd.read_parquet(scores_path)

    y_true = df["is_insider"].values.astype(int)
    s_full = df["score_proposed"].values
    s_time = df["score_time"].values
    s_count = df["score_count"].values
    s_pattern = df["score_pattern"].values

    # Construct configurations
    configs: Dict[str, np.ndarray] = {
        "Full Proposed Tri-Modal (EVT + Copula)": s_full,
        "Ablation: No EVT (Simple Average)": (s_time + s_count + s_pattern) / 3.0,
        "Ablation: Time-Engine Only (Von Mises)": s_time,
        "Ablation: Count-Engine Only (MAD + iForest)": s_count,
        "Ablation: Pattern-Engine Only (Transformer)": s_pattern,
        "Pairwise: Time + Count (No Pattern)": (s_time + s_count) / 2.0,
        "Pairwise: Time + Pattern (No Count)": (s_time + s_pattern) / 2.0,
        "Pairwise: Count + Pattern (No Time)": (s_count + s_pattern) / 2.0,
    }

    records = []
    logger.info("Evaluating ablation configurations & computing Wilcoxon significance...")
    for name, scores in configs.items():
        metrics = evaluate_soc_performance_summary(y_true, scores, budgets=(0.5, 1.0, 2.0), k_list=(10, 25))
        
        # Compute Wilcoxon signed-rank test against full model on attack days
        stat, p_val, is_sig = AblationSuite.compute_wilcoxon_significance(
            scores_proposed=s_full,
            scores_baseline=scores,
            y_true=y_true
        )

        row = {
            "Configuration": name,
            **metrics,
            "wilcoxon_stat": round(stat, 2),
            "p_value": float(f"{p_val:.4e}"),
            "statistically_significant": is_sig,
        }
        records.append(row)

    df_ablations = pd.DataFrame(records)
    df_ablations.sort_values(by=["dr_at_1.0_pct", "pr_auc"], ascending=False, inplace=True)
    df_ablations.reset_index(drop=True, inplace=True)

    # Save to CSV
    csv_path = output_dir / "ablation_metrics.csv"
    df_ablations.to_csv(csv_path, index=False)
    logger.info(f"Saved ablation metrics to {csv_path}")

    # Generate LaTeX
    latex_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Ablation Analysis and Wilcoxon Statistical Significance ($p < 0.01$)}",
        "\\begin{tabular}{lcccc}",
        "\\hline",
        "\\hline",
        "Configuration & DR@0.5\\% & DR@1.0\\% & PR-AUC & $p$-value \\\\",
        "\\hline"
    ]
    for _, row in df_ablations.iterrows():
        p_str = f"{row['p_value']:.4f}" if row['p_value'] >= 0.0001 else "< 0.001"
        if row["Configuration"].startswith("Full"):
            p_str = "--- (Ref)"
        latex_lines.append(
            f"{row['Configuration']} & {row['dr_at_0.5_pct']:.4f} & {row['dr_at_1.0_pct']:.4f} & {row['pr_auc']:.4f} & {p_str} \\\\"
        )
    latex_lines.extend([
        "\\hline",
        "\\hline",
        "\\end{tabular}",
        "\\end{table}"
    ])
    latex_path = output_dir / "table_ablation.tex"
    with open(latex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(latex_lines))
    logger.info(f"Saved LaTeX ablation table to {latex_path}")

    print("\n" + "=" * 80)
    print("ABLATION STUDY & STATISTICAL SIGNIFICANCE RESULTS")
    print("=" * 80)
    print(df_ablations[["Configuration", "dr_at_0.5_pct", "dr_at_1.0_pct", "pr_auc", "p_value", "statistically_significant"]].to_string(index=False))
    print("=" * 80 + "\n")

    return df_ablations


def main():
    parser = argparse.ArgumentParser(description="Run scientific ablations and significance testing.")
    parser.add_argument("--scores", type=Path, default=Path("results/empirical_anomaly_scores.parquet"), help="Path to anomaly scores.")
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Results output directory.")

    args = parser.parse_args()
    scores_path = args.scores.resolve()
    if not scores_path.exists():
        logger.error(f"Scores file not found at {scores_path}. Run scripts/run_empirical_evaluation.py first.")
        sys.exit(1)

    run_ablations(scores_path=scores_path, output_dir=args.output_dir.resolve())


if __name__ == "__main__":
    main()
