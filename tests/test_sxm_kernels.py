import unittest
from uni3sim_pro.sxm_model import cases, step_ops


class KernelTests(unittest.TestCase):
    def test_qwen_final_norm_covers_all_scheduled_tokens_before_logits_selection(self):
        ops = step_ops((("p", 0, 32), ("p", 0, 32)))
        self.assertEqual(ops["rms", 64, 1, 0], 1)
        self.assertEqual(ops["add_rms", 64, 1, 0], 72)
        self.assertEqual(ops["rms", 2, 1, 0], 0)
        for name in ("q_norm", "k_norm", "rope", "kv_write"):
            self.assertEqual(ops[name, 64, 1, 0], 36)
            self.assertIn((name, 2048, 1, 0), cases("train"))
            self.assertIn((name, 1536, 1, 0), cases("holdout"))
        self.assertEqual(ops["lm_head", 2, 1, 0], 1)

    def test_cpu_torchrun_uses_the_same_collective_calls_as_cuda_worker(self):
        from uni3sim_pro.sxm_probe import cpu_contract_cases

        self.assertEqual({c[0] for c in cpu_contract_cases()}, {"o", "ar", "ag", "peer_duplex", "cache_copy"})
