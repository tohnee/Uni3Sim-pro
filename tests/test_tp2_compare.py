import unittest
from copy import deepcopy

from tests.tp2_fixture import fixture_micro, journals
from uni3sim_pro.tp2_merge import merge


def captures(target="h200"):
    return {
        arm: {tag: merge(*journals(arm, tag, target)) for tag in ("train", "eval")} for arm in ("on", "off")
    }


class ComparisonTests(unittest.TestCase):
    def compare(self, cap, micro):
        from uni3sim_pro.tp2_analysis import compare_pair

        return compare_pair(cap, micro, "conformance")

    def test_micro_replacement_on_matching_dispatch_and_independent_train_eval(self):
        cap = captures()
        micro = fixture_micro(cap["on"]["eval"])
        report = self.compare(cap, micro)
        self.assertFalse(report["hardware_run_performed"])
        on = report["arms"]["on"]
        self.assertEqual(on["training_repriced"]["counts"]["service_only:custom"], 288)
        self.assertEqual(on["training_repriced"]["counts"]["micro:torch_nccl"], 4)
        self.assertEqual(on["training_repriced"]["counts"]["micro:pynccl"], 4)
        self.assertEqual(report["arms"]["off"]["training_repriced"]["counts"]["micro:pynccl"], 292)
        ag = next(r for r in on["collectives"] if r["kind"] == "all_gather")
        self.assertEqual((ag["input_bytes"], ag["output_bytes"], ag["calls"]), (303872, 607744, 4))
        self.assertEqual(ag["outer_minus_inner_same_rank_p50_ns"], 2500)
        self.assertEqual(ag["inner_rankmax_p50_ns"], 18200)
        self.assertEqual(ag["micro_rankmax_p50_ns"], 1550)
        self.assertEqual(ag["packet_h200_ns"], 26250)
        self.assertLess(
            on["replay"]["observed_steps"][0]["predicted_ns"], cap["on"]["train"]["steps"][0]["gpu_ns"]
        )
        self.assertIsNotNone(on["replay"]["first_shape_difference"])
        branches = on["replay"]["branches"]
        self.assertAlmostEqual(
            branches["free"]["output_tok_s"], 2 * branches["free"]["output_tok_s_per_allocated_gpu"]
        )
        self.assertIn("output_tok_s", report["on_minus_off"]["free"])
        self.assertIn("mlperf-server", on["metric_views"])
        self.assertEqual(set(report["paired_requests"]), {"a", "b"})
        original = on["replay"]["observed_steps"][0]["predicted_ns"]
        for s in micro["shapes"]:
            if s["kind"] == "all_gather":
                for rank in s["samples_by_rank_ns"]:
                    rank[:] = [v + 500 for v in rank]
                s["samples_rank_max_ns"] = [v + 500 for v in s["samples_rank_max_ns"]]
        self.assertEqual(
            self.compare(cap, micro)["arms"]["on"]["replay"]["observed_steps"][0]["predicted_ns"],
            original + 500,
        )

    def test_incompatible_training_workload_or_micro_is_rejected(self):
        for change in (
            "run",
            "source",
            "gpu",
            "topology",
            "samples",
            "shape",
            "plan",
            "provenance",
            "flag",
            "runtime",
            "runset",
        ):
            with self.subTest(change=change):
                cap = captures()
                micro = deepcopy(fixture_micro(cap["on"]["eval"]))
                if change == "run":
                    cap["on"]["train"]["run_id"] = cap["on"]["eval"]["run_id"]
                if change == "source":
                    micro["hardware_run_performed"] = True
                if change == "gpu":
                    micro["hardware"][1]["uuid"] = "elsewhere"
                if change == "topology":
                    micro["topology"] = "other"
                if change == "samples":
                    micro["shapes"][0]["samples_rank_max_ns"][1] += 1
                if change == "shape":
                    micro["shapes"].pop()
                if change == "plan":
                    cap["off"]["eval"]["requests"][0]["prompt_ids"][0] += 1
                if change == "provenance":
                    micro["source_artifact_sha256"] = "garbage"
                if change == "flag":
                    cap["off"]["eval"]["profile"]["custom_all_reduce"] = "on"
                if change == "runtime":
                    micro["versions"]["cuda"] = "other"
                if change == "runset":
                    cap["off"]["train"]["run_id"] = cap["on"]["eval"]["run_id"]
                with self.assertRaises(ValueError):
                    self.compare(cap, micro)

    def test_h20_keeps_h200_packet_prior_out_of_target_errors(self):
        cap = captures("h20")
        report = self.compare(cap, fixture_micro(cap["off"]["eval"]))
        ag = next(x for x in report["arms"]["off"]["collectives"] if x["kind"] == "all_gather")
        self.assertEqual(ag["packet_h200_ns"], 26250)
        self.assertIsNone(ag["target_packet_minus_micro_pct"])
