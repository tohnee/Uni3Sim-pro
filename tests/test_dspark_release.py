import copy
import json
import unittest
from pathlib import Path


class DSparkReleaseTests(unittest.TestCase):
    def test_four_arms_and_rollback_survive_packaging(self):
        from scripts import check_interconnect_release as checker

        self.assertTrue(
            hasattr(checker, "verify_dspark"),
            "missing four-arm and KV release verification",
        )
        src = Path(__file__).resolve().parents[1] / "evidence/dspark"
        tp4, tp8 = [json.loads((src / f"tp{tp}.json").read_text()) for tp in (4, 8)]
        for n, r in ((4, tp4), (8, tp8)):
            check = checker.verify_dspark(r, r, n)
            self.assertGreater(check["rolled_back_positions"], 0)
            self.assertEqual(check["committed_tokens"], 14)
        invalid = copy.deepcopy(tp4)
        invalid["on"]["fixed"]["events"]["a"][1]["kv"]["target_after"] += 1
        with self.assertRaises(ValueError):
            checker.verify_dspark(invalid, invalid, 4)
        with self.assertRaises(ValueError):
            checker.verify_dspark(tp4, tp8, 4)
