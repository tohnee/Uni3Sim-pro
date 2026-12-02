import unittest
from importlib.util import find_spec


class MechanismEvidenceTests(unittest.TestCase):
    def test_same_trace_exposes_bounded_suffix_and_warm_cache(self):
        self.assertIsNotNone(
            find_spec("scripts.ds41_mechanisms"),
            "missing cross-chunk evidence generator",
        )
        from scripts.ds41_mechanisms import report

        rows = {
            (r["prefill_policy"], r["engram"], r["tp"]): r for r in report()["cases"]
        }
        self.assertEqual(len(rows), 12)
        reference = rows["reference", "host_cold", 4]
        bounded = rows["ced_bounded", "host_cold", 4]
        for case in (reference, bounded):
            self.assertEqual(case["prefill"]["encoder_layer_tokens"], 20 * 257)
            self.assertEqual(case["prefill"]["boundary_rows"], 257)
            self.assertEqual(case["decode"]["decoder_layer_tokens"], 60)
        self.assertEqual(reference["prefill"]["decoder_layer_tokens"], 20 * 257)
        self.assertEqual(bounded["prefill"]["decoder_layer_tokens"], 20 * 128)
        self.assertLess(bounded["prefill"]["flops"], reference["prefill"]["flops"])
        self.assertEqual(bounded["decode"]["flops"], reference["decode"]["flops"])
        self.assertLess(
            rows["reference", "host_lru", 4]["prefill"]["host_bytes"],
            reference["prefill"]["host_bytes"],
        )
        self.assertEqual(rows["reference", "device", 4]["decode"]["host_bytes"], 0)
