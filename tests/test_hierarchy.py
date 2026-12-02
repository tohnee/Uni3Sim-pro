import importlib.util
import unittest


class HierarchyTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("uni3sim_pro.hierarchy"), "missing tier integration")
        from uni3sim_pro.hierarchy import Hierarchy, kv_bytes_per_token
        self.Hierarchy, self.kv = Hierarchy, kv_bytes_per_token

    def test_gqa_geometry_uses_kv_heads_and_two_arrays(self):
        self.assertEqual(self.kv({"num_hidden_layers":36, "num_key_value_heads":8, "head_dim":128},2),147456)
        with self.assertRaises(ValueError):
            self.kv({"num_hidden_layers":36, "num_key_value_heads":8, "head_dim":128},0)

    def test_promoted_bytes_are_written_once_and_dependency_is_visible_before_use(self):
        h = self.Hierarchy("HBF", "peer")
        first = h.supply("promote", 0, 4096, 0)
        second = h.supply("promote", 0, 4096, first["end_ns"])
        self.assertEqual([e["operation"] for e in first["events"]],["read","write"])
        self.assertGreaterEqual(first["events"][1]["issue_ns"], first["events"][0]["end_ns"])
        self.assertEqual(second["events"], [])
        self.assertEqual(second["end_ns"], first["end_ns"])

    def test_backing_restore_joint_split_and_cascade_have_distinct_paths(self):
        for mode, expected in [("restore", ["DDR","HBM"]),("joint", ["HBM","HBF"])]:
            h=self.Hierarchy("HBF","peer")
            r=h.supply(mode,0,8192,0,hot_bytes=4096 if mode=="joint" else 0)
            self.assertEqual([e["medium"] for e in r["events"]],expected)
            if mode=="joint":
                self.assertEqual(sum(e["requested_bytes"] for e in r["events"]),8192)
                self.assertEqual(r["end_ns"],max(e["end_ns"] for e in r["events"]))
        peer=self.Hierarchy("HBF","peer").supply("direct",0,4096,0)
        casc=self.Hierarchy("HBF","cascade").supply("direct",0,4096,0)
        self.assertGreater(casc["end_ns"],peer["end_ns"])
        self.assertTrue(any(e["medium"]=="bridge" for e in casc["events"]))

    def test_bad_partition_and_out_of_capacity_rejected_before_allocating(self):
        h=self.Hierarchy("HBF","peer")
        for addr,n,hot in ((0,4096,5000),(0,4096,1),(h.hot.capacity,4096,0)):
            with self.assertRaises(ValueError):
                h.supply("joint" if hot else "promote",addr,n,0,hot_bytes=hot)
