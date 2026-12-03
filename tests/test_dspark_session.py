"""Exercise all observed/control entry points with a real loopback streaming client."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from shlex import quote

ROOT = Path(__file__).resolve().parents[1]


class SparkSessionTests(unittest.TestCase):
    def test_public_jobs_stream_bursts_then_pair_two_independent_modes(self):
        with tempfile.TemporaryDirectory() as name:
            work = Path(name)
            wrapper = work / "python"
            wrapper.write_text(
                "#!/bin/sh\nshift 2\nexec "
                + quote(sys.executable)
                + ' -m tests.glm_loopback_server --family ds41 "$@"\n'
            )
            wrapper.chmod(0o755)
            plan = work / "plan.json"
            plan.write_text(
                json.dumps(
                    {
                        "requests": [
                            {
                                "id": "a",
                                "at_ns": 0,
                                "prompt_ids": [9, 12],
                                "output_tokens": 6,
                            },
                            {
                                "id": "b",
                                "at_ns": 100,
                                "prompt_ids": [11, 15, 17],
                                "output_tokens": 4,
                            },
                        ]
                    }
                )
            )

            def execute(cmd):
                p = subprocess.run(
                    cmd,
                    check=False,
                    cwd=ROOT,
                    env=dict(
                        os.environ, DS41_PYTHON=str(wrapper), SIM_PYTHON=sys.executable
                    ),
                    text=True,
                    capture_output=True,
                    timeout=45,
                )
                self.assertEqual(p.returncode, 0, p.stderr)

            run = work / "job"
            execute(
                [
                    "bash",
                    "scripts/dspark-paired.slurm",
                    "h20-sxm-141gb",
                    "4",
                    str(run),
                    "3",
                    "--plan",
                    str(plan),
                    "--budget",
                    "32",
                    "--startup-timeout",
                    "15",
                    "--engram-placement",
                    "host",
                ]
            )
            for k, label in ((0, "off"), (3, "on")):
                for mode in ("observed", "control"):
                    folder = run / (label + "-" + mode)
                    sess = json.loads((folder / "session.json").read_text())
                    self.assertFalse(sess["hardware_run_performed"])
                    self.assertEqual(sess["dspark_k"], k)
                    if k and mode == "observed":
                        trace = json.loads((folder / "trace.json").read_text())
                        self.assertTrue((folder / "scheduler.drafts.jsonl").is_file())
                        self.assertTrue(trace["drafter_after"]["a"])
                        self.assertEqual(len(trace["request_events"]), 2)
                        self.assertTrue(
                            any(
                                e["first_rejected_id"] is not None
                                for e in trace["request_events"]["a"]
                            )
                        )
                    if mode == "control":
                        self.assertFalse((folder / "scheduler.jsonl").exists())
            out = run / "comparison"
            trace = json.loads((out / "trace.json").read_text())
            self.assertEqual(trace["world_size"], 4)
            self.assertEqual(trace["requests"][1]["at_ns"], 100)
            report = json.loads((out / "comparison.json").read_text())
            self.assertEqual(report["observed_input_kind"], "cpu_loopback")
            self.assertEqual(report["matched_output_requests"], 2)
            self.assertEqual(set(report["client_errors"]), {"on", "off"})
            self.assertEqual(set(report["client_errors"]["on"]), {"fixed", "free"})
            self.assertEqual(set(report["observer_effect"]), {"on", "off"})
            self.assertFalse(report["hardware_run_performed"])
            replay = json.loads((out / "replay.json").read_text())
            rates = work / "rates.json"
            rates.write_text(
                json.dumps(dict(replay["assumptions"]["rates"], step_launch_ns=100000))
            )
            recalibrated = work / "adjusted"
            execute(
                [
                    sys.executable,
                    "-m",
                    "uni3sim_pro.dspark_pair",
                    "--off",
                    str(run / "off-observed"),
                    "--on",
                    str(run / "on-observed"),
                    "--rates",
                    str(rates),
                    "--out",
                    str(recalibrated),
                ]
            )
            adjusted = json.loads((recalibrated / "comparison.json").read_text())
            self.assertEqual(
                adjusted["observed_client_scores"], report["observed_client_scores"]
            )
            self.assertNotEqual(adjusted["client_errors"], report["client_errors"])
