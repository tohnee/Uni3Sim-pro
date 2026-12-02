"""Exercise the public job interface with actual HTTP and a deterministic CPU server."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from shlex import quote

ROOT = Path(__file__).resolve().parents[1]
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "08c8657f02291e11b6f6b63e0e16014f8e748518"


class DSSessionTests(unittest.TestCase):
    def test_no_speculative_cpu_session_reaches_both_replays_and_independent_control(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            wrapper = work / "python"
            wrapper.write_text(
                "#!/usr/bin/env bash\nset -eu\n"
                'if [[ "$1" == "-m" && "$2" == "uni3sim_pro.ds41_probe" ]]; then\n'
                "  shift 2\n  exec "
                + quote(sys.executable)
                + ' -m tests.glm_loopback_server --family ds41 "$@"\nfi\n'
                + "exec "
                + quote(sys.executable)
                + ' "$@"\n'
            )
            wrapper.chmod(0o755)
            for mode in ("observed", "control"):
                folder = work / mode
                p = subprocess.run(
                    [
                        "bash",
                        "scripts/ds41-session.slurm",
                        mode,
                        "h20-sxm-141gb",
                        "8",
                        str(folder),
                        "--engram-placement",
                        "device",
                        "--budget",
                        "32",
                        "--startup-timeout",
                        "15",
                    ],
                    cwd=ROOT,
                    env=dict(
                        os.environ, DS41_PYTHON=str(wrapper), SIM_PYTHON=sys.executable
                    ),
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=45,
                )
                self.assertEqual(p.returncode, 0, p.stderr)

                def read(name, directory=folder):
                    return json.loads((directory / name).read_text())

                self.assertFalse(read("session.json")["hardware_run_performed"])
                self.assertEqual(read("session.json")["model"], MODEL)
                client = read("client.json")
                self.assertTrue(client["session_id"])
                self.assertEqual(client["session_id"], client["workload"]["session_id"])
                self.assertEqual(
                    client["session_id"], read("session.json")["session_id"]
                )
                self.assertEqual(client["workload"]["revision"], REVISION)
                self.assertEqual(client["workload"]["speculative_tokens"], 0)
                if mode == "observed":
                    journal = [
                        json.loads(row)
                        for row in (folder / "scheduler.jsonl").read_text().splitlines()
                    ]
                    self.assertEqual(journal[0]["session_id"], client["session_id"])
                    self.assertEqual(
                        read("trace.json")["session_id"], client["session_id"]
                    )
                    from uni3sim_pro import ds41_model
                    from uni3sim_pro.glm_capture import join

                    with self.assertRaisesRegex(ValueError, "session"):
                        join(
                            dict(client, session_id="other"), journal, model=ds41_model
                        )
                    replay = read("replay.json")
                    self.assertEqual(replay["model"], MODEL)
                    for branch in ("fixed", "free"):
                        self.assertEqual(
                            replay[branch]["scores"]["inferencex"]["output_tokens"],
                            client["scores"]["inferencex"]["output_tokens"],
                        )
                    self.assertTrue(replay["client_comparison"])
                    self.assertTrue(read("trace.json")["steps"])
                else:
                    self.assertFalse((folder / "scheduler.jsonl").exists())

    def test_public_ds41_command_has_distinct_model_entry(self):
        result = subprocess.run(
            [sys.executable, "-m", "uni3sim_pro", "ds41", "--help"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for cmd in ("smoke", "replay", "predict"):
            self.assertIn(cmd, result.stdout)
