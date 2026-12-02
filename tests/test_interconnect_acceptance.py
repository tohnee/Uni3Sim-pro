import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from uni3sim_pro.fabric import ROOT, Fabric, Operation, Unavailable
from uni3sim_pro.packet import native_input


class AcceptanceTests(unittest.TestCase):
    def test_abstains_before_ns3_lane_limit_and_keeps_independent_holdout(self):
        with self.assertRaises(Unavailable):
            native_input(Operation("all_reduce", "ring", (0, 1), 4096), Fabric(lanes=128))
        from uni3sim_pro.fabric_search import search

        grid = {"axes": [{"lanes": list(range(1, 11))}], "top_fraction": 0.3}
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / "s"
            r = search(
                grid,
                ROOT / "evidence/interconnect/qwen-roofline",
                dest,
                lambda op, f, seed: {"ns": 5000 // f.lanes},
                budget=2,
                holdout=3,
                seed=11,
            )
            with gzip.open(dest / "candidates.jsonl.gz", "rt") as stream:
                rows = list(map(json.loads, stream))
            self.assertEqual(r["packet_attempted"], 5)
            self.assertEqual(sum(x["audit_group"] == "holdout" and not x["shortlisted"] for x in rows), 3)
            self.assertFalse(r["exhaustive_packet_coverage"])

    def test_source_only_cluster_plan_uses_real_tensor_shapes_and_reports_distributions(self):
        with tempfile.TemporaryDirectory() as d:
            plan = Path(d) / "plan.json"
            p = subprocess.run(
                [
                    sys.executable,
                    "scripts/measure_collectives.py",
                    "--run",
                    "evidence/interconnect/qwen-packet",
                    "--plan",
                    "--out",
                    str(plan),
                ],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            data = json.loads(plan.read_text())
            self.assertFalse(data["hardware_run_performed"])
            self.assertEqual(data["world_size"], 2)
            self.assertEqual(
                sorted(
                    (x["kind"], x["input_bf16_elements"], x["output_bf16_elements"]) for x in data["shapes"]
                ),
                [("all_gather", 151936, 303872), ("all_reduce", 5120, 5120), ("all_reduce", 20480, 20480)],
            )
            from scripts.measure_collectives import comparisons, distribution

            self.assertEqual(distribution([10, 25, 15])["p50_ns"], 15)
            for op in data["shapes"]:
                op["samples_rank_max_ns"] = [int(op["predicted_ns"] * 2)] * 3
            diffs = comparisons(data["shapes"])
            self.assertEqual(diffs["mape_vs_hardware_pct"], 50.0)
