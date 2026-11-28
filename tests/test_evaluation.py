"""
Unit tests for Phase 8: SOC-Centric Metrics, BenchmarkRunner, and AblationSuite.
"""

import unittest
import numpy as np

from src.evaluation.ablation_suite import AblationSuite
from src.evaluation.benchmark_runner import BenchmarkRunner
from src.evaluation.metrics import (
    compute_detection_rate_at_budget,
    compute_precision_at_k,
    compute_pr_auc,
    compute_roc_auc,
)


class TestEvaluation(unittest.TestCase):
    def setUp(self):
        # 1,000 user-days, with 10 true attacks (1% positive rate)
        self.N = 1000
        self.y_true = np.zeros(self.N, dtype=int)
        self.attack_indices = [10, 25, 45, 80, 150, 200, 300, 500, 700, 950]
        self.y_true[self.attack_indices] = 1

        # Excellent model: assigns top 10 scores to the true attacks
        self.scores_perfect = np.zeros(self.N, dtype=float)
        for rank, idx in enumerate(self.attack_indices):
            self.scores_perfect[idx] = 0.99 - (rank * 0.01)

        # Baseline model: random noise
        np.random.seed(42)
        self.scores_random = np.random.uniform(0.0, 1.0, size=self.N)

    def test_detection_rate_at_budget_and_precision_at_k(self):
        # With budget 1.0% (top 10 samples of 1000):
        # Perfect model puts all 10 attacks in top 10 -> DR@1% = 1.0, Precision@10 = 1.0
        dr_perf = compute_detection_rate_at_budget(self.y_true, self.scores_perfect, budget_pct=1.0)
        p10_perf = compute_precision_at_k(self.y_true, self.scores_perfect, k=10)

        self.assertEqual(dr_perf, 1.0)
        self.assertEqual(p10_perf, 1.0)

        # Random model should have low DR@1%
        dr_rand = compute_detection_rate_at_budget(self.y_true, self.scores_random, budget_pct=1.0)
        self.assertLess(dr_rand, 0.4)

    def test_pr_auc_and_roc_auc(self):
        pr_perf = compute_pr_auc(self.y_true, self.scores_perfect)
        roc_perf = compute_roc_auc(self.y_true, self.scores_perfect)

        self.assertAlmostEqual(pr_perf, 1.0, places=2)
        self.assertAlmostEqual(roc_perf, 1.0, places=2)

    def test_benchmark_runner_and_latex_export(self):
        runner = BenchmarkRunner(budgets=[0.5, 1.0], k_values=[10])
        models = {
            "Perfect Model": self.scores_perfect,
            "Random Baseline": self.scores_random
        }
        df_res = runner.run_benchmark(self.y_true, models)

        self.assertEqual(len(df_res), 2)
        self.assertIn("Model", df_res.columns)
        self.assertIn("dr_at_1.0_pct", df_res.columns)
        self.assertEqual(df_res.iloc[0]["Model"], "Perfect Model")

        latex_str = runner.to_latex_table(df_res, caption="Unit Test Benchmark")
        self.assertIn("\\begin{table*}", latex_str)
        self.assertIn("Perfect Model", latex_str)

    def test_ablation_suite_and_wilcoxon_significance(self):
        suite = AblationSuite()
        time_sc = self.scores_perfect * 0.7
        count_sc = self.scores_perfect * 0.8
        pattern_sc = self.scores_perfect * 0.6
        fused_sc = self.scores_perfect

        df_ablation = suite.run_subdetector_ablations(
            self.y_true, time_sc, count_sc, pattern_sc, fused_sc
        )
        self.assertEqual(len(df_ablation), 7)
        self.assertIn("Configuration", df_ablation.columns)

        # Statistical significance test against random baseline
        w_stat, p_val, is_sig = suite.compute_wilcoxon_significance(
            fused_sc, self.scores_random, self.y_true
        )
        self.assertTrue(is_sig, "Superior model must achieve p < 0.01 against random baseline.")
        self.assertLess(p_val, 0.01)


if __name__ == "__main__":
    unittest.main()
