import copy
import unittest


class SxmModelTests(unittest.TestCase):
    def test_qwen_shapes_kv_geometry_and_disjoint_workloads(self):
        from uni3sim_pro.sxm_model import geometry, cases, step_ops

        self.assertEqual(geometry("qkv", 8), (8, 2560, 3072))
        self.assertEqual(geometry("gate_up", 4), (4, 2560, 9728))
        self.assertEqual(geometry("lm_head", 2), (2, 2560, 75968))
        self.assertEqual(set(cases("train")) & set(cases("holdout")), set())
        ops = step_ops((("p", 0, 4), ("p", 0, 4)))
        self.assertEqual(ops["prefill", 4, 2, 0], 36)
        self.assertEqual(ops["ar", 8, 1, 0], 73)
        self.assertEqual(ops["ag", 2, 1, 0], 1)
        self.assertEqual(step_ops((("d", 4, 1), ("d", 5, 1)))["decode", 6, 2, 0], 36)
        self.assertEqual(step_ops((("p", 0, 4), ("d", 7, 1)))["mixed", 8, 2, 4], 36)
        self.assertEqual(step_ops((("p", 16, 4),))["extend", 20, 1, 4], 36)
        self.assertIn(("h2d", 1179648, 1, 0), cases("train"))

    def test_fit_uses_only_training_and_validates_rank_sample_identity(self):
        from uni3sim_pro.sxm_model import fit, Bank, validate_service
        from tests.sxm_fixture import measurement

        a, b = [measurement("h100-sxm-80gb", s) for s in ("train", "holdout")]
        profile = fit(a, b)
        self.assertFalse(profile["hardware_run_performed"])
        self.assertEqual(profile["holdout"]["qkv"]["n_cases"], 7)
        base = Bank(profile).estimate(("qkv", 3, 1, 0))
        self.assertEqual(base[1], "interpolate")
        for row in b["rows"]:
            for rank in row["ranks"]:
                rank["gpu_ns"] = [2 * n for n in rank["gpu_ns"]]
        self.assertEqual(Bank(fit(a, b)).estimate(("qkv", 3, 1, 0)), base)
        self.assertNotEqual(fit(a, b)["holdout"], profile["holdout"])
        for mutation in ("uuid", "duplicate", "source", "sku", "nan", "missing", "boot", "id"):
            y = copy.deepcopy(b)
            if mutation == "uuid":
                y["machine"]["devices"][0]["uuid"] = "foreign"
            if mutation == "duplicate":
                y["rows"][-1] = y["rows"][0]
            if mutation == "source":
                y["source_kind"] = "cuda"
            if mutation == "sku":
                y["target"] = "h20-sxm-141gb"
            if mutation == "boot":
                y["machine"]["host_boot_id"] = "other"
            if mutation == "id":
                y["run_id"] = a["run_id"]
            if mutation == "nan":
                y["rows"][0]["ranks"][0]["gpu_ns"][0] = float("nan")
            if mutation == "missing":
                y["rows"].pop()
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                fit(a, y)
        with self.assertRaises(ValueError):
            validate_service(profile, {"kind": "vllm_cuda", "profile": {}})

    def test_native_step_cost_adds_rank_local_kernels_then_takes_slowest_rank(self):
        from uni3sim_pro.sxm_model import fit, Bank, NodeCosts
        from tests.sxm_fixture import measurement

        bank = Bank(fit(*(measurement("h20-sxm-141gb", s) for s in ("train", "holdout"))))
        costs = NodeCosts(bank)
        shape = (("p", 0, 4), ("p", 0, 4))
        row = costs.explain(shape)
        self.assertEqual(costs.lookup(shape)[0], max(row["per_rank_ns"]))
        self.assertTrue(all(n > 0 for n in row["per_rank_ns"]))
        self.assertEqual(sum(p["count"] for p in row["components"] if p["case"][0] == "ag"), 1)
        self.assertEqual(row["network_method"], "standalone_nccl")
