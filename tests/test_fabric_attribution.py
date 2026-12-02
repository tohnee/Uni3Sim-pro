import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from uni3sim_pro.fabric import ROOT


class AttributionTests(unittest.TestCase):
    def test_published_plot_uses_paired_candidates_and_retains_opposite_signs(self):
        from scripts.plot_interconnect import series

        errors, contributions = series(ROOT / "evidence/interconnect")
        self.assertEqual(len(errors), 5515)
        self.assertEqual(contributions["all_reduce"], [0.876, -3.796])
        self.assertEqual(contributions["all_gather"], [1.605, 1.605])

    def test_attributes_each_matching_step_and_preserves_signed_cancellation(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "report"
            p = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "uni3sim_pro",
                    "fabric",
                    "compare",
                    "--run",
                    "evidence/interconnect/qwen-surrogate",
                    "--reference",
                    "evidence/interconnect/qwen-packet",
                    "--out",
                    str(out),
                ],
                cwd=ROOT,
                text=True,
                check=False,
                capture_output=True,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            r = json.loads(out.read_text())
            self.assertEqual([s["step_delta_ns"] for s in r["steps"]], [2481, -2191, -2191, -2191])
            self.assertTrue(all(abs(s["residual_delta_ns"]) <= 1 for s in r["steps"]))
            self.assertEqual(
                sorted(v["contribution_ns"] for v in r["steps"][1]["shapes"].values()), [-3796, 1605]
            )
            self.assertEqual(r["hardware_measured_locally"], False)
            self.assertGreater(r["metrics"]["ttft_ns"]["signed_pct"], 0)
            self.assertLess(r["metrics"]["tpot_ns"]["signed_pct"], 0)
