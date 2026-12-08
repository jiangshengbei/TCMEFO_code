import unittest

import numpy as np
import pandas as pd

from evaluate_ranked_metrics import rank_candidates, tie_boundary
from run_enrichment_comparison import ALL, BASELINE, bh_adjust


class CorrectedPValueTests(unittest.TestCase):
    def test_bh_adjustment(self):
        np.testing.assert_allclose(bh_adjust([0.01, 0.04, 0.03, 0.002]),
                                   [0.02, 0.04, 0.04, 0.008])

    def test_enrichment_filters_and_ranks_by_adjusted_value(self):
        frame = pd.DataFrame([
            ("1", "原始显著但校正不显著", 0.001, 0.06, 3, "已计算"),
            ("1", "边界值", 0.002, 0.05, 2, "已计算"),
            ("1", "未校正", 0.001, np.nan, 2, "已计算"),
            ("1", "甲", 0.02, 0.04, 1, "已计算"),
            ("1", "乙", 0.01, 0.04, 2, "已计算"),
            ("1", "丙", 0.03, 0.03, 1, "已计算"),
        ], columns=["方剂ID", "功效名称", "超几何p值", "BH-FDR", "处方命中数k", "计算状态"])
        ranking = rank_candidates(frame, ALL)["1"]
        self.assertEqual([term.term for term in ranking], ["丙", "乙", "甲"])
        self.assertEqual(ranking[0].score, 0.03)
        self.assertEqual(ranking[1].p_value, 0.01)
        self.assertEqual(tie_boundary(ranking, 2), (2, 1, True))

    def test_baseline_remains_ranked_by_frequency(self):
        frame = pd.DataFrame([("1", "甲", 1), ("1", "乙", 2)],
                             columns=["方剂ID", "功效名称", "直接标注频数"])
        self.assertEqual([item.term for item in rank_candidates(frame, BASELINE)["1"]],
                         ["乙", "甲"])


if __name__ == "__main__":
    unittest.main()
