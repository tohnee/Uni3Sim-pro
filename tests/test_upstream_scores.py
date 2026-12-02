import importlib.util
import json
from pathlib import Path
import unittest


class UpstreamScoreTests(unittest.TestCase):
    def test_official_calculators_match_both_virtual_qwen_requests(self):
        self.assertIsNotNone(importlib.util.find_spec("scripts.check_upstream_scores"),"missing independent scorers")
        from scripts.check_upstream_scores import compare
        trace=json.loads((Path(__file__).resolve().parents[1]/"evidence/qwen-cap1/trace.json").read_text())
        r=compare(trace)
        self.assertTrue(r["passed"])
        self.assertEqual(r["loadgen"]["p99_ttft_ns"],22534397)
        self.assertEqual(r["loadgen"]["p99_tpot_ns"],4499892)
        self.assertAlmostEqual(r["inferencex"]["p90_ttft_ns"],20732693.4,places=3)
