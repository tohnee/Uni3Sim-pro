"""Exercise the timed test server via the public TP8 observed session entry."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from shlex import quote

ROOT = Path(__file__).resolve().parents[1]


class TimedFixtureTests(unittest.TestCase):
    def test_generate_per_rank_intervals_and_join_real_loopback_sse(self):
        from uni3sim_pro.dspark_timeline import build_timeline

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            wrap = work / "python"
            wrap.write_text(
                "#!/bin/sh\nshift 2\nexec "
                + quote(sys.executable)
                + ' -m tests.glm_loopback_server --family ds41 "$@"\n'
            )
            wrap.chmod(0o755)
            for k in (0, 3):
                out = work / f"run-{k}"
                p = subprocess.run(
                    [
                        "bash",
                        "scripts/ds41-session.slurm",
                        "observed",
                        "h100-sxm-80gb",
                        "8",
                        str(out),
                        "--dspark-k",
                        str(k),
                        "--engram-placement",
                        "host",
                        "--budget",
                        "32",
                        "--startup-timeout",
                        "15",
                    ],
                    cwd=ROOT,
                    env=dict(
                        os.environ,
                        SIM_PYTHON=sys.executable,
                        DS41_PYTHON=str(wrap),
                        UNI3SIM_PHASECAL="1",
                    ),
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=45,
                )
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertEqual(len(list(out.glob("phases-rank-*.jsonl"))), 8)
                timeline = build_timeline(out)
                self.assertEqual(set(timeline["requests"]), {"a", "b", "c"})
                self.assertEqual(
                    sum(
                        len(r["committed_ids"])
                        for rr in timeline["requests"].values()
                        for r in rr
                    ),
                    28,
                )
                self.assertFalse(timeline["hardware_run_performed"])
                self.assertGreater(timeline["batches"][0]["verify_ns"], 0)
                if k:
                    self.assertTrue(any(b["draft_ns"] for b in timeline["batches"]))
