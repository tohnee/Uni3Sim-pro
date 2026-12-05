"""Optional PyTorch CPU contract check using actual module hooks and top-k tensors."""

import unittest

import torch
from torch import nn

from uni3sim_pro.qwen4_observe import install_qwen


class Selected(nn.Module):
    def forward(self, scores, positions, scratch):
        for i, pos in enumerate(positions):
            visible = (int(pos) + 1) // 4
            k = min(visible, 512)
            scratch[i].fill_(-1)
            scratch[i, :k] = scores[i, :visible].topk(k).indices
        return scratch, None


class Router:
    def set_capture_fn(self, fn):
        self.capture_fn = fn

    def select(self, scores):
        ids = scores.topk(8).indices
        self.capture_fn(ids)
        return ids


def model():
    root = nn.Module()
    root.layers = nn.ModuleList()
    for idx in range(40):
        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.experts = nn.Module()
        layer.mlp.experts.router = Router()
        if idx % 4 == 3:
            layer.self_attn = nn.Module()
            layer.self_attn.indexer = Selected()
        root.layers.append(layer)
    return root


class HookTest(unittest.TestCase):
    def test_snapshot_preserves_actual_ids_across_scratch_reuse_and_truncation(self):
        generator = torch.Generator().manual_seed(47)
        target = model()
        h = install_qwen(target)
        members = [
            {"id": "long", "before": 2051, "scheduled": 1},
            {"id": "short", "before": 6, "scheduled": 2},
        ]
        positions = torch.tensor([2051, 6, 7], dtype=torch.long)
        scratch = torch.empty((3, 512), dtype=torch.int32)
        qsa = {}
        moe = {}
        h.begin()
        for i, layer in enumerate(target.layers):
            if hasattr(layer, "self_attn"):
                scores = torch.rand((3, 513), generator=generator)
                ids, _ = layer.self_attn.indexer(scores, positions, scratch)
                qsa[str(i)] = [x[x >= 0].tolist() for x in ids]
            ids = layer.mlp.experts.router.select(
                torch.rand((3, 256), generator=generator)
            )
            moe[str(i)] = ids.tolist()
            ids.fill_(0)
        scratch.fill_(0)
        rows = h.finish(members)["observations"]
        self.assertEqual(rows["status"], "complete")
        self.assertEqual([len(x) for x in qsa["3"]], [512, 1, 2])
        self.assertIn(512, qsa["3"][0])
        self.assertNotEqual(qsa["3"], qsa["7"])
        self.assertEqual(rows["qsa"], qsa)
        self.assertEqual(rows["moe"], moe)
