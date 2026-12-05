import unittest


class SummaryTest(unittest.TestCase):
    def test_table_shows_units_missing_data_and_signed_regressions(self):
        from uni3sim_pro.tp8_fit import errors
        from uni3sim_pro.tp8_summary import render

        target = {"p90_ttft_ns": 10e6, "output_tok_s": 50}
        prediction = {
            "baseline": {"p90_ttft_ns": 8e6, "output_tok_s": 52},
            "calibrated": {"p90_ttft_ns": 14e6, "output_tok_s": 51},
        }
        diag = {
            "mae_ns": 1000,
            "batches": [{"signed_cost_error_ns": -3e6}],
            "first_free_divergence": None,
        }
        pair = {
            "control": {"inferencex": errors(target, prediction)},
            "observed": {"baseline": diag, "calibrated": diag},
            "control_message_coverage": {"exact_size_hits": 0, "calls": 12},
        }
        report = {
            "acceptance": {"status": "pass"},
            "family": "ds41",
            "target": "h20",
            "hardware_run_performed": False,
            "evaluation": {"allowed": pair},
        }
        artifact = {
            "parameters": {"rates": {"step_launch_ns": 1}, "admission_lag_ns": 100},
            "fit": {"gpu_time_scale": 1, "messages": {"usable_group_samples": 0}},
        }
        text = render(report, {"allowed": artifact})
        for s in (
            "CPU",
            "P90 TTFT (ms)",
            "-2.000",
            "+4.000",
            "扩大",
            "缩小",
            "缺样本",
            "0/12",
            "无分歧",
        ):
            self.assertIn(s, text)
