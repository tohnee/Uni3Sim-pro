import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("h20-sxm-141gb", "h100-sxm-80gb")


class SxmPipelineTests(unittest.TestCase):
    def test_cluster_entry_points_holdout_replay_and_cross_board_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            reports = []
            for target in TARGETS:
                out = Path(tmp) / target
                cmd = ["bash", "scripts/calibrate-sxm.slurm", "smoke", target, str(out)]
                result = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                report = json.loads((out / "sxm-report.json").read_text())
                self.assertEqual(report["target"], target)
                self.assertFalse(report["hardware_run_performed"])
                self.assertGreater(report["operators"]["holdout"]["decode"]["n_cases"], 1)
                self.assertGreater(len(report["storage"]["combined_streams"]), 0)
                self.assertEqual(report["storage"]["physical_counters"], "uncollected")
                arm = report["arms"]["on"]
                self.assertEqual(set(arm["cost_models"]), {"operators", "service_adjusted"})
                self.assertTrue(arm["allgather"])
                for model in arm["cost_models"].values():
                    self.assertIn("p90_ttft_ns", model["errors"]["free"])
                    self.assertIn("p99_tpot_ns", model["errors"]["locked_profile"])
                    self.assertIn("output_tok_s_per_allocated_gpu", model["branches"]["client"])
                    self.assertTrue(model["by_step"][0]["components"])
                reports.append(report)
            from uni3sim_pro.sxm_cli import cross_board

            result = cross_board(*reports)
            self.assertFalse(result["hardware_run_performed"])
            self.assertIsNone(result["observed_h100_over_h20"])
            for change in ("target", "cohort_sha256", "kind", "service_contract"):
                bad = copy.deepcopy(reports[1])
                if change == "kind":
                    bad["source_kind"] = "cuda"
                else:
                    bad[change] = "changed"
                with self.subTest(change=change), self.assertRaises(ValueError):
                    cross_board(reports[0], bad)

    def test_service_panel_includes_long_mixed_arrivals_and_plan_runs_without_gpu(self):
        from uni3sim_pro.sxm_cli import panel_workload
        from uni3sim_pro.vllm_client import check_plan

        data = panel_workload()
        check_plan(data, 2304)
        self.assertGreaterEqual(max(len(r["prompt_ids"]) for r in data["requests"]), 2048)
        self.assertGreater(len({r["at_ns"] for r in data["requests"]}), 2)
        self.assertEqual(data, panel_workload())
        for target in TARGETS:
            p = subprocess.run(
                [sys.executable, "-m", "uni3sim_pro", "sxm", "plan", "--target", target],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            plan = json.loads(p.stdout)
            self.assertGreater(plan["train_cells"], 100)
            self.assertEqual(plan["sku"]["nominal_gb"], 141 if target == TARGETS[0] else 80)
