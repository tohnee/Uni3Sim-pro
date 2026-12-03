"""CPU/CUDA-environment tests for isolated DSpark operator fragments."""

import unittest
from types import SimpleNamespace as NS

import torch

from uni3sim_pro import ds41_probe
from uni3sim_pro.ds41_model import text_config


class SparkOperatorTests(unittest.TestCase):
    def test_replay_writer_overwrites_first_rejected_row_and_preserves_anchor(self):
        self.assertTrue(hasattr(ds41_probe, "write_next_kv"))
        b, k = 3, 3
        accepted = torch.tensor([0, 1, k])
        original = torch.arange(b * (k + 2), dtype=torch.float).view(b, k + 2, 1)
        pages = original.clone()
        new = torch.full((b, 1), 100.0)
        updated = ds41_probe.write_next_kv(pages, accepted, new)
        self.assertTrue(torch.equal(updated.squeeze(1), new))
        for i in range(b):
            write_at = 1 + accepted[i].item()
            self.assertTrue(torch.equal(pages[i, :write_at], original[i, :write_at]))
            self.assertTrue(
                torch.equal(pages[i, write_at + 1 :], original[i, write_at + 1 :])
            )
            self.assertEqual(pages[i, write_at, 0].item(), 100.0)

    def test_first_mismatch_and_stop_clip_leave_only_committed_rows_visible(self):
        self.assertTrue(hasattr(ds41_probe, "greedy_prefix_lengths"))
        ids = torch.tensor([[2, 3, 4], [7, 8, 9], [1, 2, 3]])
        target = torch.tensor([[2, 3, 4], [10, 8, 9], [1, 77, 3]])
        self.assertEqual(
            ds41_probe.greedy_prefix_lengths(ids, target).tolist(), [3, 0, 1]
        )

    def test_draft_fragments_use_checkpoint_taps_experts_and_markov_rank(self):
        self.assertTrue(hasattr(ds41_probe, "draft_fragments"))
        cfg = text_config()
        ops, dims = ds41_probe.draft_fragments(
            torch, NS(tp=4, rows=2, dspark_k=5), cfg, True
        )
        self.assertEqual(dims["tap_layers"], [37, 38, 39])
        self.assertEqual(dims["markov_rank"], 256)
        self.assertEqual(ops["dspark_context_projection"]().shape, (2, dims["hidden"]))
        self.assertEqual(ops["dspark_context_wkv"]().shape, (2, 3, dims["kv_dim"]))
        self.assertEqual(ops["dspark_markov_replicated"]().shape, (2, 5, 1024))
        ops8, dims8 = ds41_probe.draft_fragments(
            torch, NS(tp=8, rows=2, dspark_k=5), cfg, True
        )
        self.assertEqual(dims8["markov_vocab_per_rank"], dims["markov_vocab_per_rank"])
        for name in (
            "dspark_context_projection",
            "dspark_context_wkv",
            "dspark_markov_replicated",
            "dspark_draft_router",
        ):
            torch.testing.assert_close(ops[name](), ops8[name]())
        weights = ops["dspark_draft_router"]()
        self.assertEqual(weights.shape, (2, 5, 3))
        self.assertEqual(weights.dtype, torch.float32)
        torch.testing.assert_close(
            weights.sum(-1), torch.full((2, 5), cfg["routed_scaling_factor"])
        )
        self.assertTrue(
            torch.equal(ops["dspark_verify_greedy"](), torch.tensor([0, 1]))
        )
        self.assertTrue(
            torch.equal(
                ops["dspark_overwrite_suffix"](), torch.zeros(2, 1, dims["kv_dim"])
            )
        )
