"""Optional numerical checks. Run with a PyTorch CPU or CUDA installation."""

import unittest

import torch


class GLMReferenceTests(unittest.TestCase):
    def test_independent_prefixes_and_absorbed_query_scale(self):
        from uni3sim_pro.glm_probe import sparse_reference

        q = torch.tensor([[[1.0, 0.0]], [[1.0, 0.0]]])
        kv = torch.tensor([[[2.0, 1.0], [0.0, 0.0]], [[4.0, 3.0], [0.0, 0.0]]])
        ids = torch.tensor([[0, 1], [0, 1]])
        result = sparse_reference(q, kv, ids, qk_dim=4)
        for i in range(2):
            prob = torch.sigmoid(kv[i, 0, 0] * 0.5)
            torch.testing.assert_close(result[i, 0], prob * kv[i, 0])

    def test_kda_recurrence_retains_decayed_state_outside_key_direction(self):
        from uni3sim_pro.glm_probe import kda_update

        s = torch.eye(2).view(1, 1, 2, 2)
        q = torch.tensor([[[0.0, 1.0]]])
        k = torch.tensor([[[1.0, 0.0]]])
        v = torch.tensor([[[3.0, 1.0]]])
        out, state = kda_update(s, q, k, v, torch.zeros_like(k), torch.ones(1, 1, 1))
        torch.testing.assert_close(state[0, 0], torch.tensor([[3.0, 1.0], [0.0, 1.0]]))
        torch.testing.assert_close(out[0, 0], torch.tensor([0.0, 2.0**-0.5]))
