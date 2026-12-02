import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from uni3sim_pro.fabric import ROOT


def cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "uni3sim_pro", "fabric", *map(str, args)],
        cwd=ROOT,
        text=True,
        check=False,
        capture_output=True,
    )


class FabricCLITests(unittest.TestCase):
    def test_operation_and_timeline_share_idempotent_geometry_and_resource_calendar(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            op = d / "op.json"
            op.write_text('{"kind":"send_recv","algorithm":"direct","ranks":[2,3],"payload_bytes":8192}')
            p = cli(
                "op",
                "--input",
                op,
                "--design",
                ROOT / "config/interconnect-h200.json",
                "--out",
                d / "opout",
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            ns = json.loads((d / "opout").read_text())["ns"]
            trace = {
                "resources": {
                    "link": {"kind": "fabric"},
                    "card": {"kind": "compute"},
                    "flash": {"kind": "memory", "medium": "HBF"},
                },
                "nodes": [
                    {"id": "cold", "resource": "flash", "op": "read", "addr": 0, "bytes": 8192},
                    {
                        "id": "restore",
                        "resource": "link",
                        "after": ["cold"],
                        "op": json.loads(op.read_text()),
                    },
                    {"id": "handoff", "resource": "link", "op": json.loads(op.read_text())},
                    {"id": "decode", "resource": "card", "duration_ns": 16000},
                    {
                        "id": "next",
                        "resource": "card",
                        "duration_ns": 2,
                        "after": ["restore", "handoff", "decode"],
                    },
                ],
            }
            path = d / "scenario"
            path.write_text(json.dumps(trace))
            p = cli(
                "timeline",
                "--input",
                path,
                "--design",
                ROOT / "config/interconnect-h200.json",
                "--out",
                d / "timeline",
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            result = json.loads((d / "timeline").read_text())
            tasks = {s["id"]: s for s in result["events"]}
            self.assertEqual(tasks["handoff"]["start_ns"], 0)
            self.assertEqual(tasks["decode"]["start_ns"], 0)
            self.assertEqual(tasks["restore"]["start_ns"], max(ns, tasks["cold"]["end_ns"]))
            self.assertEqual(tasks["restore"]["end_ns"] - tasks["restore"]["start_ns"], ns)
            self.assertEqual(result["logical_network_bytes"], 16384)
            self.assertEqual(result["end_ns"], max(16000, tasks["restore"]["end_ns"]) + 2)
            trace["nodes"][0]["after"] = ["next"]
            path.write_text(json.dumps(trace))
            p = cli(
                "timeline",
                "--input",
                path,
                "--design",
                ROOT / "config/interconnect-h200.json",
                "--out",
                d / "bad",
            )
            self.assertNotEqual(p.returncode, 0)
            self.assertFalse((d / "bad").exists())

    def test_sweep_cli_and_published_h200_anchor(self):
        if not list((ROOT / "runs/protobridge-bin/scratch").glob("*gpu-cluster-sim*")):
            self.skipTest("native build required")
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            p = cli("anchors", "--out", d / "anchors")
            self.assertEqual(p.returncode, 0, p.stderr)
            rows = json.loads((d / "anchors").read_text())["rows"]
            self.assertEqual([r["ns"] for r in rows], [38308, 1353580])
            self.assertEqual([r["reference_us"] for r in rows], [37.24, 1347.65])
            p = cli(
                "sweep",
                "--run",
                ROOT / "evidence/interconnect/qwen-roofline",
                "--grid",
                ROOT / "config/interconnect-grid-small.json",
                "--packet-budget",
                2,
                "--out",
                d / "sweep",
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertLessEqual(json.loads((d / "sweep/summary.json").read_text())["packet_attempted"], 2)

    def test_protocol_matrix_records_executed_middleware_and_topology(self):
        if not list((ROOT / "runs/protobridge-bin/scratch").glob("*gpu-cluster-sim*")):
            self.skipTest("native build required")
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "protocols.json"
            p = cli("profiles", "--input", ROOT / "config/interconnect-profiles.json", "--out", out)
            self.assertEqual(p.returncode, 0, p.stderr)
            rows = json.loads(out.read_text())["rows"]
            self.assertTrue(
                {"ns3::NcclProtocolModel", "ns3::UbProtocolModel", "ns3::McclProtocolModel"}
                <= {r["result"]["protocolModel"] for r in rows}
            )
            self.assertTrue(
                all(
                    r["result"]["endpointTxPackets"] > 0 and r["result"]["status"] == "complete"
                    for r in rows
                )
            )
