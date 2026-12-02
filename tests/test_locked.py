import importlib.util
import unittest
from tests.test_replay import artifact


class LockedTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("uni3sim_pro.locked"), "missing fixed schedule replay")
        from uni3sim_pro.locked import reprice, first_difference
        from uni3sim_pro.replay import extract
        self.reprice, self.diff = reprice, first_difference
        self.trace = extract(artifact(), {"x":(4,4)})

    def test_reprice_changes_first_token_and_final_completion_preserving_tokens(self):
        output=self.reprice(self.trace, {"p":600000000})
        self.assertEqual(output["requests"][0]["chunks"], [[800000000,1],[1200000000,3]])
        self.assertEqual(output["requests"][0]["complete_ns"],1200000000)
        d=self.diff(self.trace,output)
        self.assertEqual(d["first_timing_difference"]["index"],0)
        self.assertIsNone(d["first_batch_difference"])
        self.assertEqual(self.trace["requests"][0]["complete_ns"],900000000)

    def test_unknown_step_and_overlapping_step_fail_closed(self):
        with self.assertRaises(ValueError): self.reprice(self.trace, {"bogus":8})
        self.trace["requests"][0]["steps"][1]["start_ns"]=450000000
        with self.assertRaises(ValueError): self.reprice(self.trace,{})
