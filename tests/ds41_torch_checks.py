"""Run with the separate PyTorch CPU/GPU environment."""

import unittest

import torch

from uni3sim_pro import ds41_probe as p


class ProbeNumerics(unittest.TestCase):
    def probe(self, tp):
        import argparse
        import json

        class Local:
            def broadcast(self, x, src):
                pass

            def all_reduce(self, x):
                pass

        cfg = json.loads((p.ROOT / "config/deepseek-v4.1-flash-1017.json").read_text())[
            "text_config"
        ]
        a = argparse.Namespace(
            tp=tp,
            phase="prefill",
            context=19,
            queries=4,
            rows=1,
            warmup=0,
            repeats=1,
            table_rows=16,
            lookup_pattern="hot",
        )
        return p.functions(torch, Local(), a, cfg, True)

    def test_engram_host_and_device_issue_only_owned_bucket_lookups(self):
        for tp, owned in [(4, 24), (8, 12)]:
            with self.subTest(tp=tp):
                ops, dims, _ = self.probe(tp)
                self.assertEqual(ops["engram_host_lookup"]().shape, (owned, 264))
                self.assertEqual(ops["engram_device_lookup"]().shape, (owned, 264))
                self.assertEqual(dims["engram_owned_lookups_per_rank"], owned)

    def test_upper_source_has_one_position_per_token_and_lower_one_per_pair(self):
        ops, dims, _ = self.probe(4)
        self.assertEqual(dims["upper_owner_positions"], 19)
        self.assertEqual(dims["lower_owner_positions"], 9)
        self.assertEqual(ops["csa2_lower_source_index"]().shape, (1, 4, 9))
        self.assertEqual(ops["csa2_source_index"]().shape, (1, 4, 19))
        self.assertEqual(ops["csa2_publish_owner_rows"]().shape[1], 4)
        self.assertEqual(dims["lower_published_per_row"], 2)

    def test_biased_topk_weights_come_from_unbiased_scores(self):
        x = torch.tensor([[0.1, 2.0, -1.0]])
        ids, weights = p.routing(x, torch.tensor([0.0, 0.0, 30.0]), 2, 1.5)
        self.assertEqual(ids.tolist(), [[2, 1]])
        scores = torch.nn.functional.softplus(x).sqrt().gather(1, ids)
        torch.testing.assert_close(weights, scores / scores.sum(-1, keepdim=True) * 1.5)

    def test_candidate_partial_tail_and_rerank_on_same_k(self):
        scores = torch.tensor([[6.0, 8.0, -1.0, 5.0, 0.0]])
        candidates = p.candidate_mask(scores, 2, 2)
        self.assertEqual(candidates.tolist(), [[True, True, False, False, True]])
        ids = p.select(torch.tensor([[1.0, 0.0, 8.0, 9.0, 20.0]]), 2, candidates)
        self.assertEqual(ids.tolist(), [[0, 4]])

    def test_sparse_attention_is_row_private_and_reuses_published_positions(self):
        cache = torch.tensor([[[3.0], [30.0]], [[6.0], [60.0]]])
        ids = torch.tensor([[1], [0]])
        q = torch.ones((2, 3, 1))
        expected = torch.tensor([30.0, 6.0])[:, None, None].expand_as(q)
        torch.testing.assert_close(p.sparse(q, cache, ids), expected)
