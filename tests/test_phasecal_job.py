import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from shlex import quote

ROOT = Path(__file__).resolve().parents[1]


class PhasecalJobTests(unittest.TestCase):
    def test_real_loopback_job_controls_are_uninstrumented_and_holdout_is_independent(
        self,
    ):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            python = base / "serve"
            python.write_text(
                "#!/bin/sh\nshift 2\nexec "
                + quote(sys.executable)
                + ' -m tests.glm_loopback_server --family ds41 "$@"\n'
            )
            python.chmod(0o755)
            plan = base / "arrivals.json"
            plan.write_text(
                json.dumps(
                    {
                        "requests": [
                            {
                                "id": "a",
                                "at_ns": 0,
                                "prompt_ids": [6, 7, 8],
                                "output_tokens": 8,
                            },
                            {
                                "id": "b",
                                "at_ns": 1000,
                                "prompt_ids": [7, 9],
                                "output_tokens": 5,
                            },
                        ]
                    }
                )
            )
            out = base / "node"
            result = subprocess.run(
                [
                    "bash",
                    "scripts/dspark-phasecal.slurm",
                    "h20-sxm-141gb",
                    str(out),
                    str(plan),
                ],
                cwd=ROOT,
                env=dict(
                    os.environ, DS41_PYTHON=str(python), SIM_PYTHON=sys.executable
                ),
                capture_output=True,
                text=True,
                timeout=100,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            sessions = set()
            for fold in ("train", "holdout"):
                for arm in ("off", "on"):
                    for mode in ("control", "observed"):
                        path = out / fold / f"{arm}-{mode}"
                        s = json.loads((path / "session.json").read_text())
                        sessions.add(s["session_id"])
                        self.assertEqual(s["world_size"], 8)
                        self.assertFalse(s["hardware_run_performed"])
                        self.assertEqual(
                            json.loads((path / "server.json").read_text())[
                                "engram_placement"
                            ],
                            "host",
                        )
                        self.assertEqual(
                            (path / "phases-scheduler.jsonl").exists(),
                            mode == "observed",
                        )
                        self.assertEqual(
                            len(list(path.glob("phases-rank-*.jsonl"))),
                            8 if mode == "observed" else 0,
                        )
                        if mode == "observed":
                            timeline = json.loads((path / "timeline.json").read_text())
                            self.assertEqual(timeline["session_id"], s["session_id"])
                            self.assertEqual(set(timeline["requests"]), {"a", "b"})
                            self.assertTrue(
                                json.loads((path / "client.json").read_text())[
                                    "clock_domain"
                                ]
                            )
            self.assertEqual(len(sessions), 8)
            report = json.loads((out / "diagnosis.json").read_text())
            self.assertEqual(report["target"], "h20-sxm-141gb")
            self.assertFalse(report["hardware_run_performed"])
