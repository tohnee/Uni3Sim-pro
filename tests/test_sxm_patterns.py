import unittest
from types import SimpleNamespace


class InputPatternTests(unittest.TestCase):
    def test_isolated_data_probes_have_reproducible_rank_and_operand_specific_generators(self):
        from uni3sim_pro.sxm_probe import seeded_generator

        class Generator:
            def __init__(self, device):
                self.device = device

            def manual_seed(self, v):
                self.seed = v
                return self

        torch = SimpleNamespace(Generator=Generator)
        values = [seeded_generator(torch, "cpu", rank, salt).seed for rank in (0, 1) for salt in range(4)]
        self.assertEqual(len(values), len(set(values)))
        self.assertEqual(seeded_generator(torch, "cpu", 1, 2).seed, values[6])
