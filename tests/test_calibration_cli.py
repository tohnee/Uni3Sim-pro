import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class WorkflowTests(unittest.TestCase):
    def cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "uni3sim_pro", "calibration", *map(str, args)],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )

    def test_cluster_plan_uses_official_server_revision_executor_and_native_connector(self):
        for mode in ("resident", "cpu-offload"):
            p = self.cli("plan", "--kv", mode, "--port", "8187")
            self.assertEqual(p.returncode, 0, p.stderr)
            cfg = json.loads(p.stdout)
            argv = cfg["server_argv"]
            self.assertEqual(argv[argv.index("--port") + 1], "8187")
            self.assertEqual(argv[argv.index("--distributed-executor-backend") + 1], "uni")
            self.assertEqual(argv[argv.index("--revision") + 1], "1cfa9a7208912126459214e8b04321603b3df60c")
            self.assertEqual("--kv-transfer-config" in argv, mode == "cpu-offload")
            if mode == "cpu-offload":
                spec = json.loads(argv[argv.index("--kv-transfer-config") + 1])
                self.assertEqual(spec["kv_connector"], "OffloadingConnector")
            self.assertEqual(cfg["hardware_run_performed"], False)

    def test_shell_smoke_uses_managed_http_and_replays_both_wire_and_analytical_fixture(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "smoke"
            args = ["bash", "scripts/calibrate-vllm.sh", "smoke", str(out)]
            env = {**os.environ, "SIM_PYTHON": sys.executable}
            p = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, env=env)
            self.assertEqual(p.returncode, 0, p.stderr[-2500:])
            c = json.loads((out / "wire/capture.json").read_text())
            self.assertEqual(c["kind"], "synthetic_fixture")
            self.assertGreater(len(c["steps"]), 2)
            self.assertTrue((out / "wire/worker.jsonl").is_file())
            self.assertEqual(
                json.loads((out / "deterministic.json").read_text())["branches"]["free"]["p90_ttft_ns"],
                2000000,
            )
            wire = json.loads((out / "wire-report.json").read_text())
            self.assertEqual(wire["run_id"], c["run_id"])
            self.assertEqual(len(wire["branches"]["client"]["per_request"]), len(c["requests"]))
            again = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, env=env)
            self.assertNotEqual(again.returncode, 0)
            self.assertEqual(json.loads((out / "wire/capture.json").read_text()), c)

    def test_copy_requirement_is_a_failed_experiment_if_no_requested_direction_observed(self):
        with tempfile.TemporaryDirectory() as d:
            p = self.cli(
                "report",
                "--capture",
                ROOT / "evidence/calibration/fixture.json",
                "--backend",
                "conformance",
                "--require-copy",
                "H2D",
                "--out",
                Path(d) / "result.json",
            )
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("H2D", p.stderr)
            self.assertFalse((Path(d) / "result.json").exists())
