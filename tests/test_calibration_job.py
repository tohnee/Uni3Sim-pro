import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tests.test_calibration import ROOT, sample


class ClusterJobTests(unittest.TestCase):
    def test_batch_script_smoke_from_spooled_location_and_protects_existing_results(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            # sbatch executes a spool copy. $0 alone cannot find project sources.
            script = ROOT / "scripts/calibrate-vllm.slurm"
            self.assertTrue(script.is_file(), "missing Slurm job")
            spool = Path(tmp) / "slurm_script"
            spool.write_bytes(script.read_bytes())
            args = ["bash", str(spool), "smoke", str(out)]
            env = dict(os.environ, SLURM_SUBMIT_DIR=str(ROOT), SIM_PYTHON=sys.executable)
            first = subprocess.run(args, cwd=tmp, env=env, capture_output=True, text=True)
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(
                json.loads((out / "wire/capture.json").read_text())["kind"], "synthetic_fixture"
            )
            again = subprocess.run(args, cwd=tmp, env=env, capture_output=True, text=True)
            self.assertNotEqual(again.returncode, 0)

    def test_offload_job_invokes_control_two_captures_and_held_out_native_report(self):
        with TemporaryDirectory() as tmp:
            temp = Path(tmp)
            fake = temp / "python"
            fake.write_text(
                "#!/usr/bin/env python3\nimport json, os,sys\nwith open(os.environ['ARGV_LOG'],'a') as f: print(json.dumps(sys.argv[1:]),file=f)\n"
            )
            fake.chmod(0o755)
            out = temp / "run"
            log = temp / "args.jsonl"
            env = dict(os.environ, VLLM_PYTHON=str(fake), SIM_PYTHON=str(fake), ARGV_LOG=str(log))
            proc = subprocess.run(
                ["bash", "scripts/calibrate-vllm.slurm", "offload", str(out)],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            calls = [json.loads(s) for s in log.read_text().splitlines()]
            action = [args[3] for args in calls]
            self.assertEqual(action, ["control", "capture", "capture", "report", "overhead"])
            for c in calls[1:3]:
                self.assertEqual(c[c.index("--kv") + 1], "cpu-offload")
                self.assertEqual(
                    [c[i + 1] for i, v in enumerate(c) if v == "--require-copy"], ["D2H", "H2D"]
                )
            self.assertEqual(calls[3][calls[3].index("--train") + 1], str(out / "training/capture.json"))
            self.assertEqual(calls[3][calls[3].index("--backend") + 1], "vllm")

    def test_client_only_control_quantifies_observer_cost_for_same_workload_and_device(self):
        from uni3sim_pro import calibration_cli as cli

        self.assertTrue(hasattr(cli, "observer_overhead"), "missing client-only comparison")
        raw = sample()
        state = dict(recipe={"capacity": 2}, device_identity="dev0", state="complete")
        plan = {"requests": [{"id": "x"}]}
        window = {k: raw[k] for k in ("window_start_ns", "window_end_ns", "requests")}
        control = {**window, "window_end_ns": window["window_end_ns"] + 2_000_000}
        result = cli.observer_overhead(window, control, state, state, plan, plan)
        self.assertAlmostEqual(result["instrumented_minus_control"]["output_tok_s"], 4 / 0.012 - 4 / 0.014)
        self.assertEqual(result["instrumented_minus_control"]["p90_ttft_ns"], 0)
        for st, pl in ((dict(state, device_identity="dev1"), plan), (state, {})):
            with self.assertRaisesRegex(ValueError, "differ"):
                cli.observer_overhead(window, control, state, st, plan, pl)
