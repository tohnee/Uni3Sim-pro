import importlib.util
import unittest


def step(step_id, generated, counts, at, phase):
    return {"backend_step": {"generated_tokens": generated, "schedule": {
        "step_id": step_id, "pool_name": "main",
        "requests": [{"request_id": key, "phase": phase, "input_tokens": tokens,
                      "computed_tokens": at, "output_tokens": 0} for key, tokens in counts.items()]}}}


def artifact():
    return {"deployment": "colocated", "backend": "conformance",
            "performance_timing_status": "unsupported_a800_analytical_launch",
            "execution_artifact": {"steps": [step("p", {"x": 1}, {"x": 4}, 0, "prefill"),
                                             step("d", {"x": 3}, {"x": 1}, 4, "decode")],
                "schedule_trace": {"entries": [
                    {"step_id": "p", "pool_name": "main", "start_time_s": 0.2, "end_time_s": 0.5},
                    {"step_id": "d", "pool_name": "main", "start_time_s": 0.5, "end_time_s": 0.9}]}},
            "deployment_plan": {"worker_pools": [{"ranks": [0]}]},
            "request_arrivals_s": [{"request_id": "x", "arrival_time_s": .1}],
            "metrics": {"requests": {"x": {"latency_s": .8, "ttft_s": .4}}}}


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("uni3sim_pro.replay"), "missing event adapter")
        from uni3sim_pro.replay import extract
        self.extract = extract

    def test_builds_ordered_request_steps_and_preserves_bundled_output(self):
        t = self.extract(artifact(), {"x": (4, 4)})
        r = t["requests"][0]
        self.assertEqual(r["chunks"], [[500000000, 1], [900000000, 3]])
        self.assertEqual([s["phase"] for s in r["steps"]], ["prefill", "decode"])
        self.assertEqual(r["steps"][0]["start_ns"], 200000000)
        self.assertEqual((r["issue_ns"], r["complete_ns"]), (100000000, 900000000))
        self.assertEqual(t["endpoint"], "virtual_engine_zero_delivery")
        self.assertEqual(t["allocated_gpus"], 1)

    def test_rejects_missing_output_or_unmatched_step_or_ambiguous_pd_endpoint(self):
        for target in ("tokens", "step", "pd"):
            d = artifact()
            if target == "tokens":
                d["execution_artifact"]["steps"][1]["backend_step"]["generated_tokens"]["x"] = 2
            elif target == "step":
                d["execution_artifact"]["schedule_trace"]["entries"][1]["step_id"] = "missing"
            else:
                d["deployment"] = "pd"
            with self.subTest(target=target), self.assertRaises(ValueError):
                self.extract(d, {"x": (4, 4)})
