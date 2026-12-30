"""Hand-computed unit tests for Recall@k, MRR@k, nDCG@k and latency stats.

Run directly:
    python tests/test_metrics.py
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.metrics import evaluate_run, latency_summary  # noqa: E402


class TestHandComputedMetrics(unittest.TestCase):
    def setUp(self):
        # Q1: 4 relevant docs (graded rel 1/2/3). Duplicate "D9" tests deduplication.
        # After dedup, top-10 = [D9, D1, D10, D2, D11, D12, D13, D14, D15, D3]:
        #   D1 (rel=2) at rank 2; D2 (rel=1) at rank 4; D3 (rel=1) at rank 10; D4 (rel=3) at rank 14.
        # Q2: 2 relevant docs; "Q2" is a self-id hit dropped when ignore_identical_ids=True.
        # After dropping "Q2", top hits = [B1, B2, A2, B3] -> A2 (rel=1) at rank 3.
        self.qrels = {
            "Q1": {"D1": 2, "D2": 1, "D3": 1, "D4": 3},
            "Q2": {"A1": 1, "A2": 1},
        }
        self.run = {
            "Q1": ["D9", "D9", "D1", "D10", "D2", "D11", "D12", "D13", "D14", "D15", "D3", "D16", "D17", "D18", "D4"],
            "Q2": ["Q2", "B1", "B2", "A2", "B3"],
        }

    def test_recall_and_mrr(self):
        m = evaluate_run(self.qrels, self.run)
        # Recall@5: Q1 hits {D1,D2}=2/4=0.5; Q2 hit {A2}=1/2=0.5 -> mean 0.5
        self.assertAlmostEqual(m["Recall@5"], 0.5)
        # Recall@10: Q1 hits {D1,D2,D3}=3/4=0.75; Q2 hit 1/2=0.5 -> mean 0.625
        self.assertAlmostEqual(m["Recall@10"], 0.625)
        # Recall@20: Q1 also hits D4 -> 4/4=1.0; Q2 still 0.5 -> mean 0.75
        self.assertAlmostEqual(m["Recall@20"], 0.75)
        # MRR@10: Q1 first relevant at rank 2 -> 0.5; Q2 first relevant at rank 3 -> 1/3 -> mean 5/12
        self.assertAlmostEqual(m["MRR@10"], (0.5 + 1.0 / 3.0) / 2.0)

    def test_ndcg_linear_beir_default(self):
        m = evaluate_run(self.qrels, self.run, gain="linear")
        # Q1 DCG = 2/log2(3) + 1/log2(5) + 1/log2(11)
        dcg1 = 2 / math.log2(3) + 1 / math.log2(5) + 1 / math.log2(11)
        # Q1 ideal rels [3, 2, 1, 1]
        idcg1 = 3 / math.log2(2) + 2 / math.log2(3) + 1 / math.log2(4) + 1 / math.log2(5)
        # Q2 DCG = 1/log2(4); ideal [1, 1]
        dcg2 = 1 / math.log2(4)
        idcg2 = 1 / math.log2(2) + 1 / math.log2(3)
        expected = ((dcg1 / idcg1) + (dcg2 / idcg2)) / 2.0
        self.assertAlmostEqual(m["nDCG@10"], expected, places=12)

    def test_ndcg_exponential_gain(self):
        m = evaluate_run(self.qrels, self.run, gain="exponential")
        dcg1 = (2**2 - 1) / math.log2(3) + (2**1 - 1) / math.log2(5) + (2**1 - 1) / math.log2(11)
        idcg1 = (2**3 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3) + 1 / math.log2(4) + 1 / math.log2(5)
        dcg2 = (2**1 - 1) / math.log2(4)
        idcg2 = (2**1 - 1) / math.log2(2) + (2**1 - 1) / math.log2(3)
        expected = ((dcg1 / idcg1) + (dcg2 / idcg2)) / 2.0
        self.assertAlmostEqual(m["nDCG@10"], expected, places=12)

    def test_flags_and_missing_run(self):
        # ignore_identical_ids=False keeps "Q2" at rank 1. Here docid "Q2" is NOT in qrels["Q2"],
        # so it occupies rank 1 and pushes relevant "A2" from rank 3 to rank 4 -> Q2 MRR = 1/4.
        m_keep = evaluate_run(self.qrels, self.run, ignore_identical_ids=False)
        self.assertAlmostEqual(m_keep["MRR@10"], (0.5 + 0.25) / 2.0)

        # When the self-id doc IS relevant in qrels, default filtering must drop it:
        qrels_self = {"Q2": {"Q2": 1, "A1": 1}}
        run_self = {"Q2": {"Q2": 10.0, "A1": 5.0}}
        self.assertAlmostEqual(evaluate_run(qrels_self, run_self, ignore_identical_ids=True)["MRR@10"], 1.0)
        self.assertAlmostEqual(evaluate_run(qrels_self, run_self, ignore_identical_ids=False)["MRR@10"], 1.0)
        qrels_self2 = {"Q2": {"A1": 1}}
        run_self2 = {"Q2": {"Q2": 10.0, "A1": 5.0}}
        self.assertAlmostEqual(evaluate_run(qrels_self2, run_self2, ignore_identical_ids=True)["MRR@10"], 1.0)
        self.assertAlmostEqual(evaluate_run(qrels_self2, run_self2, ignore_identical_ids=False)["MRR@10"], 0.5)

        # Missing query in run counts as 0, still divided by len(qrels)
        m_missing = evaluate_run(self.qrels, {"Q2": self.run["Q2"]})
        # Q1 all zeros; Q2 Recall@5=0.5, MRR@10=1/3 -> mean halved
        self.assertAlmostEqual(m_missing["Recall@5"], 0.25)
        self.assertAlmostEqual(m_missing["MRR@10"], (1.0 / 3.0) / 2.0)

        # Dict-of-scores run format works identically to ranked list
        m_ref = evaluate_run(self.qrels, self.run)
        m_dict = evaluate_run(self.qrels, {"Q1": {d: 100 - i for i, d in enumerate(self.run["Q1"])},
                                           "Q2": {d: 100 - i for i, d in enumerate(self.run["Q2"])}})
        self.assertAlmostEqual(m_dict["Recall@20"], m_ref["Recall@20"])

    def test_latency_percentiles(self):
        s = latency_summary(list(range(1, 101)))  # 1..100 ms
        self.assertAlmostEqual(s["p50_ms"], 50.5)
        self.assertAlmostEqual(s["p95_ms"], 95.05)
        self.assertAlmostEqual(s["mean_ms"], 50.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
