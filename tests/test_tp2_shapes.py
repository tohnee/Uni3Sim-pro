import unittest
from copy import deepcopy

from tests.test_tp2_compare import captures, fixture_micro


class ServiceShapesTests(unittest.TestCase):
    def setup_case(self):
        cap = captures("h20")
        micro = fixture_micro(cap["on"]["eval"])
        for arms in cap.values():
            for raw in arms.values():
                for s in raw["steps"]:
                    for worker in s["rank_steps"]:
                        op = worker["ops"][-1]
                        op.update(input_shape=[1, 75968], output_shape=[1,151936], input_bytes=151936, output_bytes=303872)
        return cap, micro

    def test_unseen_gather_is_priced_only_by_its_own_training_shape(self):
        from scripts.measure_collectives import supplemental_plan
        from uni3sim_pro.tp2_analysis import compare_pair

        cap, micro = self.setup_case()
        training = [cap[a]["train"] for a in ("on", "off")]
        extra = supplemental_plan(micro, training)
        self.assertEqual(len(extra["shapes"]), 1)
        shape = extra["shapes"][0]
        self.assertEqual(
            (shape["kind"], shape["input_elements"], shape["output_elements"], shape["predicted_ns"]),
            ("all_gather", 75968, 151936, None),
        )
        extra.update(
            {
                k: deepcopy(micro[k])
                for k in ("hardware", "versions", "topology", "nccl_env", "repeats", "source_kind")
            }
        )
        shape.update(samples_by_rank_ns=[[30, 40, 50], [60, 70, 80]], samples_rank_max_ns=[60, 70, 80])
        result = compare_pair(cap, micro, "conformance", supplemental=extra)
        ag = next(r for r in result["arms"]["on"]["collectives"] if r["kind"] == "all_gather")
        self.assertEqual(ag["micro_rankmax_p50_ns"], 70)
        self.assertIsNone(ag["packet_h200_ns"])
        self.assertEqual(
            result["arms"]["off"]["missing_service_reference_shapes"], [["all_gather", 303872, "bfloat16"]]
        )
        extra["training_run_ids"] = ["wrong"]
        with self.assertRaises(ValueError):
            compare_pair(cap, micro, "conformance", supplemental=extra)

    def test_h20_cannot_receive_a_h200_model_hardware_mape(self):
        from scripts.measure_collectives import reference_errors

        cap, micro = self.setup_case()
        self.assertEqual(
            reference_errors(micro, ["NVIDIA H20", "NVIDIA H20"])["status"], "reference_sku_mismatch"
        )
        self.assertIn("mape_vs_hardware_pct", reference_errors(micro, ["NVIDIA H200", "NVIDIA H200"]))
