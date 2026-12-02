"""Hardware-independent checks for the pinned DeepSeek serving contract."""

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from uni3sim_pro import ds41_probe as probe


def args(target="h100-sxm-80gb", tp=8, placement="auto"):
    return argparse.Namespace(
        target=target,
        tp=tp,
        engram_placement=placement,
        port=8123,
        max_len=4096,
        budget=512,
        max_seqs=4,
    )


class ClusterTest(unittest.TestCase):
    def test_four_skus_and_explicit_strategies(self):
        for target, tp, placement, status in [
            ("h100-sxm-80gb", 4, "host", "unsupported"),
            ("h100-sxm-80gb", 8, "host", "published_recipe"),
            ("h20-sxm-141gb", 4, "host", "experimental"),
            ("h20-sxm-141gb", 8, "device", "experimental"),
        ]:
            with self.subTest(target=target, tp=tp):
                p = probe.plan(args(target, tp))
                self.assertEqual(
                    (p["engram_placement"], p["full_model_status"]), (placement, status)
                )
                self.assertFalse(p["hardware_run_performed"])
        for target, tp in [("h100-sxm-80gb", 8), ("h20-sxm-141gb", 4)]:
            self.assertEqual(
                probe.plan(args(target, tp, "device"))["full_model_status"],
                "unsupported",
            )
        self.assertEqual(
            probe.plan(args("h20-sxm-141gb", 8, "host"))["engram_placement"], "host"
        )

    def test_command_uses_reference_prefill_native_text_and_explicit_placement(self):
        with patch.dict(
            "os.environ", {"UNI3SIM_DS41_JOURNAL": "/trace", "DS41_MODEL_DIR": "/model"}
        ):
            p = probe.plan(args())
        cmd = p["serve_argv"]
        self.assertEqual(cmd[cmd.index("serve") + 1], "/model")
        self.assertEqual(
            cmd[cmd.index("--scheduler-cls") + 1],
            "uni3sim_pro.ds41_scheduler.DS41TraceScheduler",
        )
        self.assertEqual(cmd[cmd.index("--tokenizer-mode") + 1], "deepseek_v41")
        self.assertEqual(
            json.loads(cmd[cmd.index("--engram-config") + 1]), {"cpu_offload": True}
        )
        self.assertEqual(p["prefill_policy"], "reference")
        self.assertNotIn("VLLM_USE_V2_MODEL_RUNNER", p["serve_env"])
        self.assertEqual(
            p["gpu_model_runner"], "vllm.v1.worker.gpu.model_runner.GPUModelRunner"
        )
        for flag in [
            "--no-swa-bounded-replay",
            "--no-async-scheduling",
            "--no-enable-prefix-caching",
            "--enforce-eager",
            "--language-model-only",
        ]:
            self.assertIn(flag, cmd)
        self.assertNotIn("--speculative-config", cmd)
        no_hook = probe.plan(args("h20-sxm-141gb", 8))
        self.assertFalse(
            json.loads(
                no_hook["serve_argv"][
                    no_hook["serve_argv"].index("--engram-config") + 1
                ]
            )["cpu_offload"]
        )

    def test_verify_shards_reject_wrong_content_and_incomplete_index(self):
        import hashlib

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard = "model.safetensors"
            data = b"1017 test"
            expected = {
                shard: {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            }
            (root / shard).write_bytes(data)
            probe.verify_shards(root, {shard}, expected)
            (root / shard).write_bytes(b"0909 test")
            with self.assertRaisesRegex(ValueError, "digest"):
                probe.verify_shards(root, {shard}, expected)
            with self.assertRaisesRegex(ValueError, "shard list"):
                probe.verify_shards(root, set(), expected)

    def test_snapshot_manifest_has_all_published_1017_shards(self):
        lock = json.loads(probe.SHARDS.read_text())
        self.assertEqual(len(lock["shards"]), 48)
        self.assertEqual(lock["revision"], probe.REVISION)
        self.assertGreater(
            sum(v["size"] for v in lock["shards"].values()), 500_000_000_000
        )
