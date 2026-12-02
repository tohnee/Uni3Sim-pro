import unittest


class ProbeTests(unittest.TestCase):
    def test_paged_geometry_supports_mixed_long_and_cached_requests(self):
        from uni3sim_pro.sxm_probe import attention_layout
        from uni3sim_pro.sxm_model import cases

        self.assertEqual(attention_layout(("mixed", 65, 4, 8)), ([8, 8, 1, 1], [8, 8, 65, 65]))
        self.assertEqual(attention_layout(("extend", 128, 2, 16)), ([16, 16], [128, 128]))
        self.assertIn(("prefill", 2048, 1, 0), cases("train"))
        self.assertIn(("prefill", 1536, 1, 0), cases("holdout"))
        self.assertFalse(set(cases("train")) & set(cases("holdout")))

    def test_same_rank_overlap_and_traffic_accounting(self):
        from uni3sim_pro.sxm_probe import movement, overlap
        from uni3sim_pro.sxm_model import KV_BLOCK

        self.assertEqual(movement("duplex", KV_BLOCK), {"h2d": KV_BLOCK, "d2h": KV_BLOCK})
        self.assertEqual(movement("peer_duplex", KV_BLOCK), {"peer_send": KV_BLOCK, "peer_recv": KV_BLOCK})
        self.assertEqual(movement("stream_copy", 20), {"device_read": 20, "device_write": 20})
        values = {
            ("o", 16, 1, 0): [8, 20],
            ("d2h", KV_BLOCK, 1, 0): [20, 8],
            ("d2h_gemm", KV_BLOCK, 1, 0): [23, 27],
        }
        row = overlap(values)[0]
        self.assertEqual(row["saved_ns_by_rank"], [5, 1])
        self.assertEqual(row["serial_ns_by_rank"], [28, 28])
        self.assertEqual(row["combined_ns_by_rank"], [23, 27])
        self.assertEqual(row["perfect_overlap_floor_ns_by_rank"], [20, 20])
