import importlib.util
import unittest
from dataclasses import replace


class FabricTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            importlib.util.find_spec("uni3sim_pro.fabric"), "missing interconnect contract"
        )
        from uni3sim_pro import fabric

        self.f = fabric

    def test_native_message_contract_conserves_per_rank_and_remote_bytes(self):
        for kind, algo, expected_d, total in [
            ("all_reduce", "ring", 128, 768),
            ("all_reduce", "tree", 128, 768),
            ("all_gather", "ring", 512, 1536),
            ("all_to_all", "pairwise", 128, 384),
            ("send_recv", "direct", 128, 128),
            ("remote_read", "request_response", 128, 192),
        ]:
            ranks = (4, 6) if kind in ("send_recv", "remote_read") else (4, 6, 8, 10)
            op = self.f.Operation(kind, algo, ranks, 128)
            self.assertEqual((op.native_bytes, op.logical_tx_bytes), (expected_d, total))
        for args in [
            ("all_reduce", "nvls", (0, 1), 32),
            ("send_recv", "direct", (0, 1, 2), 32),
            ("all_to_all", "pairwise", (1, 1), 32),
            ("all_gather", "ring", (0, 1), True),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.f.Operation(*args)

    def test_baseline_and_protocol_aware_estimator_use_units_and_actual_upstream(self):
        f = self.f
        op = f.Operation("all_reduce", "ring", (0, 1, 2, 3), 4096)
        cfg = f.Fabric(lane_gbps=16, lanes=1, link_ns=100)
        self.assertEqual(f.estimate(op, cfg, "baseline"), 15000 + 600 + 3072)
        clean = f.estimate(op, f.Fabric(), "surrogate")
        # At 4 KiB LL startup is 15 us, with a positive wire and propagation cost.
        self.assertGreater(clean, 15000)
        self.assertGreater(f.estimate(op, replace(f.Fabric(), link_ns=900), "surrogate"), clean)
        bigger = f.Operation("all_reduce", "ring", tuple(range(8)), 1 << 24)
        self.assertGreater(
            f.estimate(bigger, replace(f.Fabric(), credits=2), "surrogate"),
            f.estimate(bigger, replace(f.Fabric(), credits=256), "surrogate"),
        )
        for bad in (
            {"link_ns": -1},
            {"lane_gbps": 0},
            {"ber": float("nan")},
            {"fec": "rs_unknown"},
            {"retry": "other"},
            {"lanes": True},
            {"retry_entries": -1},
        ):
            with self.assertRaises(ValueError):
                f.Fabric(**bad)

    def test_read_prices_two_dependent_legs_and_one_remote_memory_service(self):
        f = self.f
        op = f.Operation("remote_read", "request_response", (2, 7), 8192)
        for mode in ("surrogate", "baseline"):
            a = f.estimate(op, f.Fabric(), mode)
            self.assertEqual(f.estimate(op, replace(f.Fabric(), remote_service_ns=600), mode) - a, 600)
            self.assertGreater(
                a, f.estimate(f.Operation("send_recv", "direct", (7, 2), 8192), f.Fabric(), mode)
            )
