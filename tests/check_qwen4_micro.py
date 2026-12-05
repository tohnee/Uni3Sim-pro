"""Optional torch-distributed integration: run with a CPU PyTorch interpreter."""

import json
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class ProbeTest(unittest.TestCase):
    def test_four_rank_gloo_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out.json"
            with socket.socket() as probe:
                probe.bind(("127.0.0.1", 0))
                port = probe.getsockname()[1]
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--master-addr=127.0.0.1",
                    f"--master-port={port}",
                    "--nproc-per-node=4",
                    "-m",
                    "uni3sim_pro.qwen4_micro",
                    "cpu",
                    "--tp",
                    "4",
                    "--target",
                    "h100-sxm-80gb",
                    "--context",
                    "2052",
                    "--rows",
                    "1",
                    "--out",
                    str(out),
                ],
                check=True,
                timeout=90,
            )
            r = json.loads(out.read_text())
            self.assertFalse(r["hardware_run_performed"])
            self.assertEqual(r["dimensions"]["index_blocks"], 513)
            self.assertEqual(r["dimensions"]["select_blocks"], 512)
            self.assertEqual(r["dimensions"]["state_shape"], [1, 8, 128, 128])
            self.assertEqual(len(r["raw_device_ns_by_rank"]), 4)
            for rank in r["raw_device_ns_by_rank"]:
                self.assertEqual(
                    set(rank),
                    {
                        "gdn_update",
                        "qsa_score_topk",
                        "ngram_row_copy",
                        "tp_all_reduce",
                        "tp_all_gather",
                    },
                )
                self.assertFalse(any(rank.values()))
