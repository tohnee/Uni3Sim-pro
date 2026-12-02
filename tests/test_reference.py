import importlib.util
import unittest
from pathlib import Path


class ReferenceTests(unittest.TestCase):
    def test_primary_logs_and_snapshots_recover_three_scores_and_denominator(self):
        self.assertIsNotNone(importlib.util.find_spec("uni3sim_pro.reference"), "missing benchmark checker")
        from uni3sim_pro.reference import verify
        r=verify(Path(__file__).resolve().parents[1]/"research")
        self.assertEqual(r["inferencex_rows"],16)
        self.assertAlmostEqual(r["pd_system_per_gpu"],104.94322133883476)
        self.assertEqual(r["mlperf"]["Lambda/Server"]["output_tok_s"],58195.83)
        self.assertEqual(r["mlperf"]["Lambda/Server"]["p99_ttft_ns"],740516100)
        self.assertEqual(r["mlperf"]["Lambda/Offline"]["output_tok_s"],65511.9)
        self.assertIsNone(r["mlperf"]["Lambda/Offline"]["p99_tpot_ns"])
