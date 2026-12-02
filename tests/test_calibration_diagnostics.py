import unittest

from tests.test_calibration import MS, sample
from uni3sim_pro.calibration import METRICS, compare_runs, measured_traces


class DiagnosticTests(unittest.TestCase):
    def test_observed_token_clock_and_per_request_residuals_survive_empty_choices(self):
        raw = sample()
        req = raw["requests"][0]
        req["first_choice_ns"] -= MS
        req["last_choice_ns"] += MS // 4
        result = compare_runs(raw)
        first = result["request_diagnostics"]["a"]
        self.assertEqual(
            (first["client_first_token_ns"], first["client_last_token_ns"]), (4.5 * MS, 6.5 * MS)
        )
        self.assertEqual(
            (first["client_first_choice_ns"], first["client_last_choice_ns"]), (3.5 * MS, 6.75 * MS)
        )
        self.assertEqual((first["client_token_ttft_ns"], first["client_token_tpot_ns"]), (4.5 * MS, 2 * MS))
        self.assertEqual(
            first["branch_errors"]["locked_host"], {"ttft_ns": 0.5 * MS, "tpot_ns": -1.25 * MS}
        )
        self.assertEqual(result["observed_steps"][0]["host_minus_gpu_ns"], MS)
        self.assertEqual(result["observed_steps"][0]["runner_host_ns"], 3 * MS - 200)

    def test_client_cannot_receive_even_an_intermediate_token_before_engine_release(self):
        raw = sample()
        req = raw["requests"][0]
        req["chunks"][0][0] = req["first_choice_ns"] = req["issue_ns"] + 3 * MS
        with self.assertRaisesRegex(ValueError, "before scheduler release"):
            measured_traces(raw)
        req = sample()["requests"][0]
        raw["requests"][0] = dict(req, chunks=[[req["chunks"][-1][0], [101, 111]]])
        measured_traces(raw)

    def test_remove_idle_with_arrival_gate_and_telescope_in_each_metric(self):
        raw = sample()
        raw["requests"][1]["issue_ns"] += 5 * MS
        result = compare_runs(raw)
        no_idle = result["branches"]["locked_no_idle"]
        self.assertEqual([r["ttft_ns"] for r in no_idle["per_request"]], [2 * MS, 2 * MS])
        self.assertEqual(result["delta_components"]["free_batch_policy"]["p90_ttft_ns"], 0)
        for metric in METRICS:
            total = sum(part[metric] for part in result["delta_components"].values())
            self.assertAlmostEqual(total, result["errors"]["free"][metric]["signed"])
        self.assertEqual(result["delta_components"]["remove_observed_idle"]["p90_ttft_ns"], -0.9 * MS)
