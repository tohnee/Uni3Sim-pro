import unittest

from tests.tp2_fixture import journals
from uni3sim_pro.tp2_merge import merge


class LayoutTests(unittest.TestCase):
    def test_different_axis_or_transposed_output_cannot_match_a_logits_gather(self):
        for change in ("axis", "output"):
            w, s, r = journals()
            op = r[1][1]["ops"][-1]
            if change == "axis":
                op.update(dim=0, output_shape=[4, 75968])
            else:
                op.update(dim=1, output_shape=[4, 75968])
            with self.assertRaises(ValueError):
                merge(w, s, r)

    def test_noncontiguous_input_keeps_its_measured_cost_and_records_layout(self):
        from tests.test_tp2_compare import captures, fixture_micro
        from uni3sim_pro.tp2_analysis import compare_pair

        cap = captures()
        for role in cap["off"].values():
            for step in role["steps"]:
                for w in step["rank_steps"]:
                    w["ops"][-1]["input_contiguous"] = False
        rep = compare_pair(cap, fixture_micro(cap["on"]["train"]), "conformance")
        ag = next(s for s in rep["arms"]["off"]["collectives"] if s["kind"] == "all_gather")
        self.assertEqual(ag["dim"], 1)
        self.assertEqual(ag["output_shape"], [2, 151936])
        self.assertFalse(ag["input_contiguous"])
        self.assertIsNone(ag["service_inner_minus_micro_pct"])
        self.assertEqual(rep["arms"]["off"]["training_repriced"]["counts"]["service_only:torch_nccl"], 4)
