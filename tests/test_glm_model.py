import hashlib
import importlib.util
import math
import unittest
from pathlib import Path


class GlmModelTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            importlib.util.find_spec("uni3sim_pro.glm_model"),
            "GLM text architecture missing",
        )
        from uni3sim_pro import glm_model

        self.m = glm_model

    def test_exact_pinned_topology_and_per_rank_cache(self):
        config = Path(__file__).resolve().parents[1] / "config/glm-5.3-flash.json"
        self.assertEqual(
            hashlib.sha256(config.read_bytes()).hexdigest(),
            "bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f",
        )
        c = self.m.text_config()
        self.assertEqual(c["layer_types"].count("linear_attention"), 34)
        self.assertEqual(c["mlp_layer_types"].count("sparse"), 42)
        for tp in (4, 8):
            a = self.m.state_bytes([4, 8, 0], tp)
            self.assertEqual(a["kda_recurrent"], 2 * 34 * 64 // tp * 128**2 * 4)
            self.assertEqual(a["kda_convolution"], 2 * 34 * 64 // tp * 128 * 3 * 3 * 2)
            self.assertEqual(a["mla_latent"], 12 * 11 * 512 * 2)
            self.assertEqual(a["total"], sum(v for k, v in a.items() if k != "total"))
            self.assertGreater(
                self.m.state_bytes([16], tp)["sparse_index"],
                self.m.state_bytes([4], tp)["sparse_index"],
            )
            self.assertEqual(self.m.state_bytes([], tp)["total"], 0)

    def test_cpu_kda_recurrent_update_is_causal_and_channel_gated(self):
        s = [[0.0, 0.0], [0.0, 0.0]]
        s, y = self.m.kda_reference(
            s, [1.0, 0.0], [1.0, 0.0], [2.0, 3.0], [0.0, 0.0], 1.0
        )
        self.assertEqual(s, [[2.0, 3.0], [0.0, 0.0]])
        self.assertAlmostEqual(y[0], 2 / math.sqrt(2))
        s, y = self.m.kda_reference(
            s, [1.0, 0.0], [1.0, 0.0], [4.0, 5.0], [math.log(0.5), 0.0], 0.5
        )
        self.assertEqual(s, [[2.5, 3.25], [0.0, 0.0]])

    def test_sparse_selection_keeps_completed_pools_and_the_causal_tail(self):
        indices = self.m.sparse_indices([0.0, 10.0, 1.0], visible=14, pool=4, topk=8)
        self.assertEqual(indices, list(range(4, 14)))
        self.assertEqual(
            self.m.sparse_indices([], visible=3, pool=4, topk=8), [0, 1, 2]
        )
        self.assertEqual(
            self.m.sparse_value_reference(
                [0.0] * 14, [[float(i)] for i in range(14)], indices
            ),
            [8.5],
        )
        with self.assertRaises(ValueError):
            self.m.sparse_indices([1.0, 2.0], visible=14, pool=4, topk=8)

    def test_router_bias_selects_ids_but_weight_uses_original_sigmoid(self):
        ids, probs = self.m.router_topk([0.0, 2.0, -2.0], [0.0, 0.0, 2.0], 2, scale=2.5)
        self.assertEqual(ids, [2, 1])
        self.assertAlmostEqual(sum(probs), 2.5)
        self.assertAlmostEqual(probs[0], 2.5 / (1 + math.exp(2)))

    def test_route_conservation_replay_invariance_and_observed_skew(self):
        members = [
            {"id": "a", "before": 7, "scheduled": 2},
            {"id": "b", "before": 0, "scheduled": 1},
        ]
        routes = {
            x["id"]: {
                str(pos): {str(l): list(range(8)) for l in range(3, 45)}
                for pos in range(x["before"], x["before"] + x["scheduled"])
            }
            for x in members
        }
        w = self.m.step_work(members, 8, routes=routes)
        self.assertEqual(w["routing"]["expert_assignments"], 3 * 42 * 8)
        self.assertEqual(w["routing"]["distinct_layer_experts"], 42 * 8)
        self.assertEqual(w["routing"]["peak_tokens_one_expert"], 3)
        self.assertEqual(w["routing"]["source"], "provided")
        self.assertEqual(w["flops_by_op"]["moe_routed"], 6 * 4096 * 2048 * 3 * 42 * 8)
        self.assertEqual(
            w["flops_by_op"]["moe_shared"], w["flops_by_op"]["moe_routed"] // 8
        )
        synthetic = self.m.step_work(members, 8)
        self.assertGreater(
            synthetic["bytes_by_op"]["weight"], w["bytes_by_op"]["weight"]
        )
        other = self.m.step_work(list(reversed(members)), 8)
        self.assertEqual(synthetic, other)
        del routes["a"]["7"]["3"]
        with self.assertRaisesRegex(ValueError, "routing"):
            self.m.step_work(members, 8, routes=routes)

    def test_sparse_topk_saturates_while_index_work_grows_and_heads_get_sharded(self):
        def measure(n):
            return self.m.step_work([{"id": "a", "before": n - 1, "scheduled": 1}], 4)

        a, b = measure(4096), measure(8192)
        self.assertEqual(
            a["flops_by_op"]["mla_attention"], b["flops_by_op"]["mla_attention"]
        )
        self.assertGreater(
            b["flops_by_op"]["mla_indexer"], a["flops_by_op"]["mla_indexer"]
        )
        self.assertEqual(
            a["flops_by_op"]["kda_recurrence"], b["flops_by_op"]["kda_recurrence"]
        )
        self.assertGreater(
            measure(4099)["flops_by_op"]["mla_attention"],
            a["flops_by_op"]["mla_attention"],
        )
        for bad_tp in (2, 0, True):
            with self.assertRaises(ValueError):
                self.m.step_work([{"id": "a", "before": 0, "scheduled": 1}], bad_tp)
