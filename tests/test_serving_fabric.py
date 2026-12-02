import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from uni3sim_pro.fabric import ROOT


class ServingFabricTests(unittest.TestCase):
    def test_tp2_prices_real_kernels_and_charges_each_once(self):
        binary = list((ROOT / "runs/protobridge-bin/scratch").glob("*gpu-cluster-sim*"))
        if not binary:
            self.skipTest("build the native interconnect first")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            config = tmp / "fabric.json"
            config.write_text('{"lane_gbps": 170, "lanes": 18, "credits": 64}')
            durations = []
            for mode in ("roofline", "surrogate", "packet"):
                dest = tmp / mode
                p = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "uni3sim_pro",
                        "simulate",
                        "--interconnect",
                        str(config),
                        "--network-backend",
                        mode,
                        "--out",
                        str(dest),
                    ],
                    cwd=ROOT,
                    check=False,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(p.returncode, 0, p.stderr[-1600:])
                report = json.loads((dest / "interconnect.json").read_text())
                trace = json.loads((dest / "trace.json").read_text())
                self.assertEqual(report["backend"], mode)
                self.assertEqual(report["kernel_count"], 296)
                self.assertEqual([len(s["calls"]) for s in report["steps"]], [74] * 4)
                self.assertEqual(len(report["shapes"]), 3)
                self.assertEqual(trace["allocated_gpus"], 2)
                self.assertEqual([sum(c for _, c in q["chunks"]) for q in trace["requests"]], [4, 4])
                costs = {s["shape_id"]: s["ns"] for s in report["shapes"]}
                for step in report["steps"]:
                    for call in step["calls"]:
                        self.assertLessEqual(abs(call["ns"] - costs[call["shape_id"]]), 1)
                    self.assertLessEqual(step["network_ns"], step["duration_ns"] + 1)
                durations.append(trace["window_end_ns"])
                if mode == "packet":
                    self.assertTrue(
                        all(s["packet"]["counters"]["endpointTxPackets"] > 0 for s in report["shapes"])
                    )
            self.assertEqual(len(set(durations)), 3)
