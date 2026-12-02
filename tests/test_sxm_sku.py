import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SXM = ("h20-sxm-141gb", "h100-sxm-80gb")


class SkuTests(unittest.TestCase):
    def test_each_target_runs_through_two_rank_holdout_and_http(self):
        for target in SXM:
            with self.subTest(target=target), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                for action in ("smoke", "transport-smoke"):
                    p = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "uni3sim_pro",
                            "tp2",
                            action,
                            "--target",
                            target,
                            "--out",
                            str(out / action),
                        ],
                        capture_output=True,
                        text=True,
                        cwd=ROOT,
                    )
                    self.assertEqual(p.returncode, 0, p.stderr)
                report = json.loads((out / "smoke" / "summary.json").read_text())
                self.assertEqual(report["target"], target)
                self.assertFalse(report["hardware_run_performed"])
                self.assertIsNone(report["messages"][0]["target_packet_minus_micro_pct"])
                self.assertEqual(
                    json.loads((out / "transport-smoke" / "capture.json").read_text())["profile"][
                        "tensor_parallel"
                    ],
                    2,
                )

    def test_board_id_memory_and_compute_capability_must_all_agree(self):
        from uni3sim_pro import sxm_sku

        cases = [
            (SXM[0], "NVIDIA H20-3e", "0x232C10DE", 140),
            (SXM[1], "NVIDIA H100 80GB HBM3", "0x233010DE", 79),
        ]
        for target, name, pci, gib in cases:
            validate = lambda n, p, b, cc: sxm_sku.verify_board(
                target, dict(name=n, memory_bytes=b * 2**30), dict(pci_device_id=p, compute_capability=cc)
            )
            self.assertEqual(validate(name, pci, gib, [9, 0])["form_factor"], "SXM5")
            for n, p, b, cc in [
                (name, pci, 30, [9, 0]),
                (name, "0x233110DE", gib, [9, 0]),
                ("NVIDIA H200", pci, gib, [9, 0]),
                (name, pci, gib, [8, 0]),
                (name, "0x232910DE", gib, [9, 0]),
            ]:
                with self.assertRaises(ValueError):
                    validate(n, p, b, cc)
