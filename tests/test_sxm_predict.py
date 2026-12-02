from argparse import Namespace
import unittest
from tests.sxm_fixture import measurement
from uni3sim_pro.sxm_model import fit


class PredictTests(unittest.TestCase):
    def test_new_arrivals_can_be_priced_without_any_service_capture(self):
        from uni3sim_pro.sxm_cli import predict

        raw = fit(*(measurement("h20-sxm-141gb", s) for s in ("train", "holdout")))
        args = Namespace(backend="conformance", max_len=128, blocks=32, cap=2, budget=64)
        plan = dict(
            requests=[dict(id="novel", at_ns=527, input_tokens=3, prompt_ids=[10, 25, 13], output_tokens=3)]
        )
        result = predict(raw, plan, args)
        self.assertFalse(result["hardware_run_performed"])
        self.assertEqual(result["trace"]["endpoint"], "virtual_engine_zero_delivery")
        self.assertEqual(result["trace"]["requests"][0]["issue_ns"], 527)
        self.assertEqual(sum(n for _, n in result["trace"]["requests"][0]["chunks"]), 3)
        self.assertEqual(result["trace"]["allocated_gpus"], 2)
        self.assertEqual(result["steps"][0]["cost_ns"], max(result["steps"][0]["pricing"]["per_rank_ns"]))
        self.assertGreater(result["scores"]["inferencex"]["output_tok_s"], 0)
        self.assertEqual(set(result["scores"]), {"inferencex", "mlperf-server", "mlperf-offline"})
        args.blocks = 1
        with self.assertRaises(ValueError):
            predict(raw, plan, args)
