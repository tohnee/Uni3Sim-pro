import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from tests.test_tp2_compare import captures, fixture_micro
from uni3sim_pro.tp2_analysis import compare_pair

ROOT = Path(__file__).resolve().parents[1]


class DiagnosticTests(unittest.TestCase):
    def test_ag_diagnostic_and_error_change_preserve_both_comparators(self):
        runs = captures()
        answer = compare_pair(runs, fixture_micro(runs["on"]["train"]), "conformance")
        ag = next(x for x in answer["reference_messages"] if x["kind"] == "all_gather")
        self.assertEqual(
            (ag["packet_h200_ns"], ag["surrogate_h200_ns"], ag["surrogate_minus_packet_ns"]),
            (26250, 27855, 1605),
        )
        self.assertEqual(ag["micro_rankmax"]["n"], 3)
        self.assertIsNone(ag["target_packet_minus_micro_pct"])
        change = answer["error_change_on_minus_off_pp"]
        expected = (
            answer["arms"]["on"]["replay"]["errors"]["free"]["p90_ttft_ns"]["percent"]
            - answer["arms"]["off"]["replay"]["errors"]["free"]["p90_ttft_ns"]["percent"]
        )
        self.assertAlmostEqual(change["free"]["p90_ttft_ns"], expected)
        self.assertEqual(answer["arms"]["on"]["dispatch"]["actual_custom_calls"], 288)
        self.assertEqual(answer["arms"]["off"]["dispatch"]["actual_custom_calls"], 0)

    def test_boot_or_runtime_environment_changed_in_workers_is_rejected(self):
        from tests.tp2_fixture import journals
        from uni3sim_pro.tp2_merge import merge

        w, s, r = journals()
        for data in r:
            data[0]["effective_nccl_env"] = s[0]["profile"]["nccl_env"]
        r[1][0]["effective_nccl_env"] = {"NCCL_ALGO": "Tree"}
        with self.assertRaisesRegex(ValueError, "NCCL"):
            merge(w, s, r)

    def test_packaged_cluster_script_can_plan_without_slurm_or_cuda(self):
        import os
        import subprocess
        import sys

        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "plan.json"
            p = subprocess.run(
                ["bash", "scripts/calibrate-tp2.slurm", "plan", "h20", str(out)],
                cwd=ROOT,
                env=dict(os.environ, SIM_PYTHON=sys.executable),
                capture_output=True,
                text=True,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(json.loads(out.read_text())["target"], "h20")
