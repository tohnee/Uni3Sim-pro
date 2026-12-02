import sys
import unittest
from tests.test_calibration import ROOT, sample
from uni3sim_pro.calibration import compare_runs


class CohortTests(unittest.TestCase):
    def test_free_scheduler_consumes_exact_observed_ids_even_with_resident_cache(self):
        repo = ROOT / "upstream/uni3sim"
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from src.serving.request_gen.request_stream import RequestSpec, RequestStream, request_stream_sha256

        raw = sample()
        reqs = [
            RequestSpec(
                (r["issue_ns"] - raw["window_start_ns"]) / 1e9,
                r["id"],
                r["prompt_tokens"],
                r["output_tokens"],
                prompt_token_ids=tuple(r["prompt_ids"]),
                output_token_ids=tuple(t for _, ids in r["chunks"] for t in ids),
            )
            for r in raw["requests"]
        ]
        result = compare_runs(raw)
        self.assertEqual(result["replay_input_sha256"], request_stream_sha256(RequestStream(reqs)))
        self.assertEqual(result["first_shape_difference"]["index"], 0)
        self.assertEqual(result["first_shape_difference"]["fixed"], [["a", 0, 4]])
        self.assertEqual(result["first_shape_difference"]["free"], [["a", 0, 4], ["b", 0, 4]])

    def test_no_gpu_context_is_retained_by_clocked_http_client_process(self):
        from unittest.mock import patch
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from uni3sim_pro import calibration_cli

        with TemporaryDirectory() as d, patch.object(calibration_cli.subprocess, "run") as call:
            call.return_value.stdout = "fixture"
            with patch.object(
                calibration_cli.subprocess, "check_output", return_value='{"uuid":"gpu42"}'
            ) as probe:
                result = calibration_cli.gpu_inventory(Path(d))
            self.assertEqual(result["uuid"], "gpu42")
            self.assertEqual(probe.call_args.args[0][0], sys.executable)
