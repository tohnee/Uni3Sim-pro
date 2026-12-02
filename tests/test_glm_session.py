import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from shlex import quote

ROOT = Path(__file__).resolve().parents[1]


class GlmSessionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.python = self.base / "launch-python"
        self.python.write_text(
            "#!/usr/bin/env bash\nset -eu\n"
            'if [[ "$1" == "-m" && "$2" == "uni3sim_pro.glm_probe" ]]; then\n'
            "  shift 2\n  exec "
            + quote(sys.executable)
            + ' -m tests.glm_loopback_server "$@"\nfi\n'
            + "exec "
            + quote(sys.executable)
            + ' "$@"\n'
        )
        self.python.chmod(0o755)

    def session(self, mode, folder, **environment):
        return subprocess.run(
            [
                "bash",
                "scripts/glm-session.slurm",
                mode,
                "h20-sxm-141gb",
                "4",
                str(folder),
                "--budget",
                "32",
                "--cap",
                "4",
                "--startup-timeout",
                "10",
            ],
            cwd=ROOT,
            env=dict(
                os.environ,
                GLM_PYTHON=str(self.python),
                SIM_PYTHON=sys.executable,
                UNI3SIM_GLM_JOURNAL=str(self.base / "contaminated"),
                **environment,
            ),
            text=True,
            capture_output=True,
            check=False,
            timeout=30,
        )

    def test_real_http_loopback_observed_and_control(self):
        for mode in ("observed", "control"):
            out = self.base / mode
            result = self.session(mode, out)
            self.assertEqual(result.returncode, 0, result.stderr)

            def read(name, folder=out):
                return json.loads((folder / name).read_text())

            client = read("client.json")
            self.assertEqual(client["scores"]["inferencex"]["completed_count"], 3)
            self.assertEqual(client["scores"]["inferencex"]["output_tokens"], 28)
            self.assertFalse(read("session.json")["hardware_run_performed"])
            self.assertFalse((self.base / "contaminated").exists())
            self.assertEqual((out / "scheduler.jsonl").exists(), mode == "observed")
            self.assertEqual((out / "replay.json").exists(), mode == "observed")
            self.assertEqual((out / "trace.json").exists(), mode == "observed")
            if mode == "observed":
                rep = read("replay.json")
                self.assertEqual(
                    rep["free"]["scores"]["inferencex"]["output_tokens"], 28
                )
                self.assertEqual(
                    rep["fixed"]["scores"]["inferencex"]["output_tokens"], 28
                )
                self.assertIsNotNone(rep["client_comparison"])
            with self.assertRaises(ProcessLookupError):
                os.killpg(read("server.json")["pid"], 0)
            duplicate = self.session(mode, out)
            self.assertNotEqual(duplicate.returncode, 0)

    def test_teardown_retries_signal_probe_while_group_is_exiting(self):
        from unittest.mock import MagicMock, patch

        from scripts.glm_session import stop_group

        server = MagicMock(pid=123)
        with patch(
            "scripts.glm_session.os.killpg",
            side_effect=[None, PermissionError(), ProcessLookupError()],
        ):
            stop_group(server)
        server.wait.assert_called()

    def test_failed_client_terminates_server_group_and_no_success_record(self):
        out = self.base / "failed"
        result = self.session("observed", out, GLM_LOOPBACK_FAIL="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((out / "session.json").exists())
        self.assertFalse((out / "client.json").exists())
        self.assertTrue((out / "server.json").exists(), result.stderr)
        pgid = json.loads((out / "server.json").read_text())["pid"]
        with self.assertRaises(ProcessLookupError):
            os.killpg(pgid, 0)
