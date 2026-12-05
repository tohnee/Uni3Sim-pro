"""Integration contracts from the public batch job to SSE and both replay modes."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from shlex import quote

ROOT = Path(__file__).resolve().parents[1]
H20 = "h20-sxm-141gb"
H100 = "h100-sxm-80gb"


def launch(*args, **env):
    return subprocess.run(
        ["bash", "scripts/unified-hopper.slurm", *map(str, args)],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=100,
        env=dict(os.environ, SIM_PYTHON=sys.executable, **env),
    )


def read(path):
    return json.loads(path.read_text())


class OfflinePlanTests(unittest.TestCase):
    def test_both_cards_launch_pure_text_host_offload_tp8_without_speculation(self):
        for family in ("ds41", "qwen4"):
            for target in (H20, H100):
                with (
                    self.subTest(family=family, target=target),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    dest = Path(tmp) / "plan"
                    p = launch(family, target, 8, dest, "--dry-run")
                    self.assertEqual(0, p.returncode, p.stderr)
                    report = read(dest / "launch.json")
                    for mode in ("observed", "control"):
                        contract = report[mode]
                        self.assertFalse(contract["hardware_run_performed"])
                        self.assertEqual(8, contract["world_size"])
                        cmd = contract["serve_argv"]
                        self.assertNotIn("--speculative-config", cmd)
                        self.assertIn("--language-model-only", cmd)
                        self.assertEqual(mode == "observed", "--scheduler-cls" in cmd)
                        self.assertTrue(
                            json.loads(cmd[cmd.index("--engram-config") + 1])[
                                "cpu_offload"
                            ]
                        )
                        self.assertEqual("1", contract["serve_env"]["HF_HUB_OFFLINE"])
                        if family == "qwen4":
                            self.assertEqual(
                                "849378c8db0d4537b7c6731738147378729d8920",
                                contract["revision"],
                            )
                            self.assertIn("--trust-remote-code", cmd)
                            self.assertEqual(
                                "bf16",
                                json.loads(cmd[cmd.index("--attention-config") + 1])[
                                    "indexer_kv_dtype"
                                ],
                            )

    def test_reject_ds41_h100_tp4_before_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = launch("ds41", H100, 4, Path(tmp) / "plan", "--dry-run")
            self.assertNotEqual(0, p.returncode)
            self.assertIn("unsupported", p.stderr)

    def test_qwen_snapshot_rejects_same_size_tokenizer_and_wrong_shard(self):
        from uni3sim_pro.qwen4_probe import verify_files

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            a, b = "tokenization_qwen4.py", "model.safetensors"
            expected = {
                a: {"size": 1, "git_blob": hashlib.sha1(b"blob 1\0a").hexdigest()},
                b: {"size": 1, "sha256": hashlib.sha256(b"b").hexdigest()},
            }
            (dest / a).write_bytes(b"a")
            (dest / b).write_bytes(b"b")
            verify_files(dest, expected)
            (dest / a).write_bytes(b"X")
            with self.assertRaisesRegex(ValueError, a):
                verify_files(dest, expected)
            (dest / a).write_bytes(b"a")
            (dest / b).write_bytes(b"Y")
            with self.assertRaisesRegex(ValueError, b):
                verify_files(dest, expected)


class OfflineSessionTests(unittest.TestCase):
    def test_loopback_pair_preserves_observed_schedule_and_fresh_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            plan = work / "plan.json"
            plan.write_text(
                json.dumps(
                    {
                        "requests": [
                            {
                                "id": "alpha",
                                "text": "Explain simulation",
                                "at_ns": 0,
                                "output_tokens": 2,
                            },
                            {
                                "id": "beta",
                                "text": "Explain state",
                                "at_ns": 0,
                                "output_tokens": 2,
                            },
                        ]
                    }
                )
            )
            for family in ("ds41", "qwen4"):
                with self.subTest(family=family):
                    wrapper = work / "python"
                    wrapper.write_text(
                        "#!/bin/bash\nset -eu\nshift 2\nexec "
                        + quote(sys.executable)
                        + f' -m tests.glm_loopback_server --family {family} "$@"\n'
                    )
                    wrapper.chmod(0o755)
                    dest = work / family
                    p = launch(
                        family,
                        H100,
                        8,
                        dest,
                        "--plan",
                        plan,
                        "--startup-timeout",
                        15,
                        **{family.upper() + "_PYTHON": str(wrapper)},
                    )
                    self.assertEqual(p.returncode, 0, p.stderr)
                    report = read(dest / "comparison.json")
                    self.assertFalse(report["hardware_run_performed"])
                    self.assertTrue(report["matched_output_ids"])
                    for branch in ("fixed", "free", "observed", "control"):
                        self.assertEqual(
                            report["scores"][branch]["inferencex"]["output_tokens"], 4
                        )
                    self.assertFalse((dest / "control" / "scheduler.jsonl").exists())
                    self.assertNotEqual(
                        read(dest / "control" / "session.json")["session_id"],
                        read(dest / "observed" / "trace.json")["session_id"],
                    )
                    replay = read(dest / "observed" / "replay.json")
                    self.assertTrue(replay["client_comparison"])
                    self.assertIn("timeline", json.dumps(replay["fixed"]))
                    self.assertIn("timeline", json.dumps(replay["free"]))
