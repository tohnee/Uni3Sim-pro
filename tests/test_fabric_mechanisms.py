import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from uni3sim_pro.fabric import ROOT


class MechanismTests(unittest.TestCase):
    def test_paired_seed_ablation_reports_packet_mechanisms_and_rates(self):
        if not list((ROOT / "runs/protobridge-bin/scratch").glob("*gpu-cluster-sim*")):
            self.skipTest("native build required")
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "study"
            p = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "uni3sim_pro",
                    "fabric",
                    "ablation",
                    "--input",
                    "config/interconnect-ablations.json",
                    "--out",
                    str(path),
                ],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            rows = {r["id"]: r for r in json.loads(path.read_text())["cases"]}
            self.assertEqual([s["seed"] for s in rows["sack"]["trials"]], [1, 2, 3, 4, 5])
            self.assertGreater(rows["sack"]["trials"][0]["counters"]["retransmittedPackets"], 0)
            self.assertGreater(rows["rs544-sack"]["trials"][0]["counters"]["fecCorrectable"], 0)
            self.assertEqual(rows["clean"]["completed"], 5)
            self.assertGreater(rows["credit32"]["trials"][0]["ns"], rows["credit256"]["trials"][0]["ns"])
