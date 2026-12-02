import unittest

from tests.test_tp2_compare import captures, fixture_micro
from uni3sim_pro.tp2_analysis import compare_pair


class MetricViews(unittest.TestCase):
    def test_label_server_endpoint_projection_and_use_its_own_denominator_for_errors(self):
        runs = captures()
        report = compare_pair(runs, fixture_micro(runs["on"]["train"]), "conformance")
        on = report["arms"]["on"]
        self.assertEqual(on["metric_endpoints"]["mlperf-server"], "SSE and virtual engine projection")
        views = on["metric_views"]["mlperf-server"]
        expected = 100 * (views["free"]["p99_ttft_ns"] / views["client"]["p99_ttft_ns"] - 1)
        self.assertAlmostEqual(
            on["metric_errors"]["mlperf-server"]["free"]["p99_ttft_ns"]["percent"], expected
        )
        self.assertEqual(
            on["policy_delta"]["p90_ttft_ns"],
            on["replay"]["branches"]["free"]["p90_ttft_ns"]
            - on["replay"]["branches"]["locked_no_idle"]["p90_ttft_ns"],
        )
