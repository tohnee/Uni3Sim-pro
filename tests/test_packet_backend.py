import importlib.util
import os
import unittest
from dataclasses import replace
from pathlib import Path

from uni3sim_pro.fabric import ROOT, Fabric, Operation, estimate


class PacketTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            importlib.util.find_spec("uni3sim_pro.packet"), "missing native packet execution"
        )
        from uni3sim_pro import packet

        self.p = packet

    def engine(self):
        paths = list((ROOT / "runs/protobridge-bin/scratch").glob("*gpu-cluster-sim*"))
        binary = os.environ.get("PROTOBRIDGE_BINARY") or (paths[0] if paths else None)
        if not binary:
            self.skipTest("build ProtoBridge with scripts/build_interconnect.py")
        return self.p.PacketEngine(Path(binary))

    def test_incomplete_or_ambiguous_native_run_is_never_scored(self):
        valid = "RESULT_START\nstatus=complete\nsimTimeNs=72\npermanentLosses=0\nRESULT_END"
        self.assertEqual(self.p.parse_result(valid)["simTimeNs"], 72)
        for broken in (
            valid.replace("complete", "incomplete"),
            valid.replace("=72", "=0"),
            valid.replace("Losses=0", "Losses=3"),
            valid + "\n" + valid,
            valid[:-5],
        ):
            with self.assertRaises(ValueError):
                self.p.parse_result(broken)

    def test_real_switched_stencil_enforces_read_response_and_exact_service_delay(self):
        engine = self.engine()
        op = Operation("remote_read", "request_response", (4, 7), 8192)
        a = engine.run(op, Fabric())
        b = engine.run(op, Fabric(remote_service_ns=700))
        # A zero-length OTP DELAY is elided. Compare two positive delays on the same graph.
        c = engine.run(op, Fabric(remote_service_ns=1400))
        self.assertEqual(c["ns"] - b["ns"], 700)
        self.assertLessEqual(abs((b["ns"] - a["ns"]) - 700), 2)
        self.assertGreater(a["counters"]["endpointTxPackets"], 1)
        self.assertEqual(b["rank_map"], [4, 7])
        self.assertGreater(
            b["ns"], engine.run(Operation("send_recv", "direct", (7, 4), 8192), Fabric())["ns"]
        )

    def test_actual_collectives_and_design_parameters_reach_the_native_injectors(self):
        engine = self.engine()
        for kind, alg, size, n in (
            ("all_reduce", "ring", 1 << 14, 4),
            ("all_reduce", "tree", 4096, 4),
            ("all_gather", "ring", 1024, 4),
            ("all_gather", "nvls", 1024, 4),
            ("all_to_all", "pairwise", 4096, 4),
        ):
            op = Operation(kind, alg, tuple(range(n)), size)
            cfg = Fabric(lane_gbps=200, credits=32, fec="rs544", retry="sack")
            r = engine.run(op, cfg)
            self.assertGreater(r["ns"], 0)
            self.assertEqual(r["raw"]["dataSize"], op.native_bytes)
            self.assertEqual(r["raw"]["bandwidthGbps"], 200)
            self.assertEqual(r["raw"]["numGpus"], n)
            self.assertGreater(r["counters"]["endpointTxPackets"], 0)
            self.assertIn("llr=sack", r["effective_config"])
            self.assertIn("vcCredits=32", r["effective_config"])
            self.assertIn("--fecEnabled=1", r["arguments"])
        no_fec = engine.run(op, Fabric(fec="none"))
        self.assertIn("--fecEnabled=0", no_fec["arguments"])

    def test_competing_traffic_and_explicit_topology_reach_both_models(self):
        engine = self.engine()
        op = Operation("all_reduce", "ring", (0, 1, 2, 3), 65536)
        f = Fabric(topology="switched", background_gbps=40)
        self.assertGreater(estimate(op, f), estimate(op, replace(f, background_gbps=0)))
        r = engine.run(op, f)
        self.assertEqual(r["raw"]["topology"], "switched")
        self.assertGreater(r["raw"]["bgP2pPacketsSent"], 0)
        with self.assertRaises(ValueError):
            engine.run(Operation("all_gather", "nvls", (0, 1), 1024), Fabric(topology="ring"))

    def test_error_injection_reaches_direct_ring_endpoints(self):
        from uni3sim_pro.fabric import Unavailable

        engine = self.engine()
        op = Operation("all_reduce", "ring", (0, 1), 40960)
        with self.assertRaises(Unavailable):
            engine.run(op, Fabric(lanes=2, ber=0.02, fec="none", retry="none"))
        recovered = engine.run(op, Fabric(lanes=2, ber=1e-5, fec="none", retry="sack"))
        self.assertGreater(recovered["counters"]["retransmittedPackets"], 0)
        self.assertGreater(recovered["ns"], engine.run(op, Fabric(lanes=2, retry="sack"))["ns"])
