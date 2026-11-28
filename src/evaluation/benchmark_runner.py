"""
Comparative Benchmarking Engine.

Runs comparative evaluations across baseline models and the Proposed Tri-Modal UEBA Framework.
Produces publication-ready comparative tables in pandas DataFrame, Markdown, and LaTeX formats.
"""

from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from src.evaluation.metrics import evaluate_soc_performance_summary
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class BenchmarkRunner:
    """
    Orchestrates comparative benchmarking against baseline models on identical test data.
    """

    def __init__(self, budgets: List[float] = [0.5, 1.0, 2.0], k_values: List[int] = [10, 25, 50]):
        self.budgets = tuple(budgets)
        self.k_values = tuple(k_values)

    def run_benchmark(
        self,
        y_true: np.ndarray,
        model_predictions: Dict[str, np.ndarray]
    ) -> pd.DataFrame:
        """
        Evaluates a suite of model predictions against ground-truth labels.
        
        Args:
            y_true: Binary ground-truth vector (1 = malicious, 0 = normal).
            model_predictions: Dictionary mapping model names to anomaly score arrays.
            
        Returns:
            Formatted comparative DataFrame.
        """
        logger.info(
            "Executing comparative benchmark across %d models on %d test samples (True Attacks = %d)...",
            len(model_predictions), len(y_true), int(np.sum(y_true))
        )

        records = []
        for model_name, scores in model_predictions.items():
            metrics = evaluate_soc_performance_summary(
                y_true=y_true,
                anomaly_scores=scores,
                budgets=self.budgets,
                k_list=self.k_values
            )
            row = {"Model": model_name, **metrics}
            records.append(row)

        df_results = pd.DataFrame(records)
        # Sort by primary operational metric: DR@1.0% budget, then PR-AUC
        sort_col = "dr_at_1.0_pct" if "dr_at_1.0_pct" in df_results.columns else "pr_auc"
        df_results.sort_values(by=[sort_col, "pr_auc"], ascending=False, inplace=True)
        df_results.reset_index(drop=True, inplace=True)

        return df_results

    @staticmethod
    def to_latex_table(df_results: pd.DataFrame, caption: str = "Comparative Performance on CERT Benchmark") -> str:
        """
        Converts benchmark DataFrame into clean IEEE Transactions LaTeX tabular format.
        """
        cols = list(df_results.columns)
        header_str = " & ".join([c.replace("_", " ").title() for c in cols]) + " \\\\"
        
        latex_lines = [
            "\\begin{table*}[t]",
            "\\centering",
            f"\\caption{{{caption}}}",
            f"\\begin{{tabular}}{{{'l' + 'c' * (len(cols) - 1)}}}",
            "\\hline",
            "\\hline",
            header_str,
            "\\hline"
        ]

        for _, row in df_results.iterrows():
            formatted_vals = []
            for col in cols:
                val = row[col]
                if isinstance(val, (float, np.floating)):
                    formatted_vals.append(f"{val:.4f}")
                else:
                    formatted_vals.append(str(val))
            latex_lines.append(" & ".join(formatted_vals) + " \\\\")

        latex_lines.extend([
            "\\hline",
            "\\hline",
            "\\end{tabular}",
            "\\end{table*}"
        ])
        return "\n".join(latex_lines)
