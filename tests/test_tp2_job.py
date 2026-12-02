import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class JobTests(unittest.TestCase):
    def cli(self, *argv, check=True):
        return subprocess.run(
            [sys.executable, "-m", "uni3sim_pro", "tp2", *map(str, argv)],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=check,
        )

    def test_plan_uses_two_worker_processes_and_only_switches_intended_backend(self):
        for target in ("h200", "h20"):
            result = self.cli("plan", "--target", target, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            plan = json.loads(result.stdout)
            self.assertFalse(plan["hardware_run_performed"])
            self.assertEqual(len(plan["messages"]), 3)
            on, off = (plan["launch"][arm]["server_argv"] for arm in ("on", "off"))
            self.assertEqual(on[on.index("--distributed-executor-backend") + 1], "mp")
            self.assertEqual(on[on.index("--tensor-parallel-size") + 1], "2")
            self.assertIn("uni3sim_pro.tp2_vllm.TP2Worker", on)
            self.assertEqual(on, [a for a in off if a != "--disable-custom-all-reduce"])
            self.assertEqual(off.count("--disable-custom-all-reduce"), 1)
            self.assertNotIn("--worker-cls", plan["control"]["server_argv"])
            self.assertIn("no-async-scheduling", " ".join(on))

    def test_smoke_merges_rank_files_and_replays_the_same_capture_via_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            result = self.cli("smoke", "--out", out, "--target", "h20", check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["target"], "h20")
            self.assertFalse(summary["hardware_run_performed"])
            self.assertEqual(summary["arms"]["on"]["eval_calls"], 296)
            self.assertEqual(summary["arms"]["off"]["eval_steps"], 4)
            self.assertEqual(len(summary["arms"]["off"]["branches"]), 3)
            self.assertEqual(len(summary["messages"]), 3)
            replay = Path(tmp) / "another.json"
            self.cli("merge", "--run", out / "on-eval", "--out", replay)
            self.assertEqual(
                json.loads(replay.read_text()), json.loads((out / "on-eval/capture.json").read_text())
            )
            self.assertNotEqual(
                self.cli("smoke", "--out", out, "--target", "h20", check=False).returncode, 0
            )
            self.assertNotEqual(
                self.cli("merge", "--run", out / "on-eval", "--out", replay, check=False).returncode, 0
            )

    def test_micro_and_hardware_driver_use_same_nccl_configuration(self):
        from scripts.measure_collectives import nccl_settings

        self.assertEqual(
            nccl_settings(dict(NCCL_ALGO="Ring", NCCL_P2P_LEVEL="NVL", OTHER="x")),
            dict(NCCL_ALGO="Ring", NCCL_P2P_LEVEL="NVL"),
        )
