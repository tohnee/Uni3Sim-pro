import unittest


class ReleaseTests(unittest.TestCase):
    def test_release_fixture_comparison_checks_source_kind_and_every_metric(self):
        from copy import deepcopy

        from scripts.check_interconnect_release import verify_tp2_summary
        from tests.test_tp2_compare import captures, fixture_micro
        from uni3sim_pro.tp2_analysis import compare_pair

        cap = captures()
        rep = compare_pair(cap, fixture_micro(cap["on"]["train"]), "conformance")
        summary = dict(
            hardware_run_performed=False,
            target="h200",
            source_kind="synthetic_fixture",
            arms={
                k: dict(eval_steps=4, eval_calls=296, branches=v["replay"]["branches"])
                for k, v in rep["arms"].items()
            },
            messages=rep["reference_messages"],
        )
        self.assertEqual(verify_tp2_summary(summary, deepcopy(summary))["calls_per_eval"], 296)
        for broken in ("metric", "truth"):
            other = deepcopy(summary)
            if broken == "metric":
                other["arms"]["off"]["branches"]["free"]["output_tok_s"] += 0.1
            else:
                other["hardware_run_performed"] = True
            with self.assertRaises(ValueError):
                verify_tp2_summary(summary, other)
