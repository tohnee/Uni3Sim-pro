import copy
import importlib.util
import unittest


def trace():
    # The client run ends at 1,000 ns. Its final issued query (b) finishes
    # before a. Both issue times deliberately differ from scheduled arrival.
    return {
        "schema": 1, "endpoint": "client", "window_start_ns": 0,
        "window_end_ns": 1000, "final_query_id": "b", "allocated_gpus": 4,
        "output_denominator_gpus": 2, "requests": [
            {"id": "a", "scheduled_ns": 100, "issue_ns": 140, "input_tokens": 7,
             "chunks": [[240, 1], [500, 2], [800, 1]], "complete_ns": 900, "status": "ok"},
            {"id": "b", "scheduled_ns": 300, "issue_ns": 350, "input_tokens": 3,
             "chunks": [[550, 1], [760, 1]], "complete_ns": 800, "status": "ok"},
        ]}


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("uni3sim_pro.metrics"), "missing scoring adapter")
        from uni3sim_pro.metrics import score
        self.score = score

    def test_inferencex_issue_clock_linear_quantile_and_two_gpu_denominators(self):
        result = self.score(trace(), "inferencex")
        self.assertEqual(result["per_request"][0]["ttft_ns"], 100)
        self.assertAlmostEqual(result["per_request"][0]["tpot_ns"], 560 / 3)
        self.assertEqual(result["p90_ttft_ns"], 190)
        self.assertAlmostEqual(result["p90_tpot_ns"], 623 / 3)
        self.assertAlmostEqual(result["p90_interactivity_tok_s"], 3e9 / 623)
        self.assertEqual(result["output_tok_s"], 6_000_000)
        self.assertEqual(result["total_tok_s"], 16_000_000)
        self.assertEqual(result["output_tok_s_per_allocated_gpu"], 1_500_000)
        self.assertEqual(result["output_tok_s_per_source_gpu"], 3_000_000)

    def test_loadgen_server_uses_scheduled_clock_last_issued_query_and_integer_tpot(self):
        data = trace()
        data["requests"][0]["complete_ns"] = 902
        result = self.score(data, "mlperf-server")
        self.assertEqual(result["per_request"][0]["tpot_ns"], 220)
        self.assertEqual(result["per_request"][0]["ttft_ns"], 140)
        self.assertEqual(result["p99_ttft_ns"], 250)
        self.assertEqual(result["p99_tpot_ns"], 250)
        self.assertEqual(result["output_tok_s"], 7_500_000)
        self.assertEqual(result["completed_sample_s"], 1_250_000)
        self.assertFalse(result["official_result"])

    def test_offline_uses_largest_sample_latency_and_has_no_latency_score(self):
        data = trace()
        for request in data["requests"]:
            request["scheduled_ns"] = request["issue_ns"] = 100
        result = self.score(data, "mlperf-offline")
        self.assertEqual(result["completed_sample_s"], 2_500_000)
        self.assertEqual(result["output_tok_s"], 7_500_000)
        self.assertIsNone(result["p99_ttft_ns"])
        self.assertIsNone(result["p99_tpot_ns"])
        with self.assertRaises(ValueError):
            self.score(trace(), "mlperf-offline")

    def test_short_outputs_fail_loadgen_token_mode_and_keep_inferencex_counts(self):
        for n in (0, 1):
            data = trace()
            data["requests"][0]["chunks"] = [[240, n]] if n else []
            result = self.score(data, "inferencex")
            if n:
                self.assertIsNone(result["per_request"][0]["tpot_ns"])
            else:
                self.assertEqual(result["failed_count"], 1)
            self.assertEqual(result["tpot_sample_count"], 1)
            with self.assertRaises(ValueError):
                self.score(data, "mlperf-server")

    def test_failed_attempts_are_reported_and_not_counted_as_success(self):
        data = trace()
        data["requests"][1]["status"] = "timeout"
        result = self.score(data, "inferencex")
        self.assertEqual((result["completed_count"], result["failed_count"]), (1, 1))
        self.assertEqual(result["output_tok_s"], 4_000_000)
        with self.assertRaises(ValueError):
            self.score(data, "mlperf-server")

    def test_rejects_reversed_time_duplicate_requests_outside_window_and_bad_card_count(self):
        for name, change in (
            ("old chunk", lambda d: d["requests"][0]["chunks"].append([335, 1])),
            ("duplicate id", lambda d: d["requests"][1].update(id="a")),
            ("short window", lambda d: d.update(window_end_ns=888)),
            ("bad denominator", lambda d: d.update(output_denominator_gpus=5)),
        ):
            with self.subTest(case=name), self.assertRaises(ValueError):
                data = copy.deepcopy(trace())
                change(data)
                self.score(data, "inferencex")
