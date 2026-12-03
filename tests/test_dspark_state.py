import importlib.util
import unittest

from uni3sim_pro.ds41_model import state_bytes, text_config


class DSparkStateTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            importlib.util.find_spec("uni3sim_pro.dspark_state"),
            "missing DSpark commit and rollback implementation",
        )
        from uni3sim_pro.dspark_state import RequestState

        self.state = RequestState

    def test_rejected_suffix_is_never_reused_in_shared_kv_or_ring(self):
        # Start just before the sliding window wraps and a ratio-2 group completes.
        prefix = list(range(1, 128))
        req = self.state("r", prefix, 200, 32, tp=4)
        for draft, accepted, sample in (
            ([999, 998, 997, 996, 995], 0, 201),
            ([202, 203, 990], 2, 204),
            ([205, 206], 2, 207),
            ([], 0, 208),
        ):
            prior = list(req.output_ids)
            b = len(prefix) + len(prior) - 1
            r = req.apply_round(draft, accepted, sample)
            self.assertEqual(r["before"], b)
            self.assertEqual(r["committed_ids"], draft[:accepted] + [sample])
            self.assertEqual(r["proposed_ids"], draft)
            self.assertEqual(r["accepted_ids"], draft[:accepted])
            self.assertEqual(r["rejected_ids"], draft[accepted:])
            self.assertEqual(
                r["first_rejected_id"],
                draft[accepted] if accepted < len(draft) else None,
            )
            self.assertEqual(r["discarded_suffix_ids"], draft[accepted + 1 :])
            self.assertEqual(
                r["replacement_id"], sample if accepted < len(draft) else None
            )
            self.assertEqual(
                r["bonus_id"], sample if accepted == len(draft) and draft else None
            )
            self.assertEqual(req.output_ids, prior + draft[:accepted] + [sample])
            processed = prefix + req.output_ids[:-1]
            self.assertEqual(req.before, len(processed))
            kv = r["kv"]
            self.assertEqual(kv["target_staged"], b + len(draft) + 1)
            self.assertEqual(kv["target_after"], len(processed))
            self.assertEqual(kv["target_rolled_back_positions"], len(draft) - accepted)
            self.assertEqual(kv["target_bytes_after"], state_bytes([len(processed)], 4))
            snap = req.kv_snapshot()
            self.assertEqual(snap["target_window"], processed[-128:])
            self.assertEqual(snap["draft_context_window"], processed[-128:])
            # Independent non-speculative recomputation from final token stream.
            config = text_config()
            for owner in config["kv_source_layer_ids"]:
                ratio = config["compress_ratios"][owner]
                n = len(processed) // ratio
                expected = [
                    tuple(processed[i * ratio : (i + 1) * ratio]) for i in range(n)
                ]
                self.assertEqual(snap["owner_groups"][owner], expected)
                self.assertEqual(snap["owner_tails"][owner], processed[n * ratio :])

    def test_eos_inside_accepted_prefix_differs_from_sampler_rollback(self):
        req = self.state("r", [1, 2], 10, 32, eos_ids=[12])
        r = req.apply_round([11, 12, 13], 3, 14)
        self.assertEqual(r["raw_sampled_ids"], [11, 12, 13, 14])
        self.assertEqual(r["committed_ids"], [11, 12])
        self.assertEqual(r["stop_reason"], "eos")
        self.assertEqual(r["kv"]["verifier_rejected_positions"], 0)
        self.assertEqual(r["kv"]["stop_trim_positions"], 2)
        self.assertEqual(r["kv"]["target_rolled_back_positions"], 2)
        self.assertEqual(req.kv_snapshot()["target_window"], [1, 2, 10, 11])
        with self.assertRaises(ValueError):
            req.apply_round([], 0, 15)

    def test_length_cap_and_one_token_prefill(self):
        req = self.state("r", [1], 2, 3)
        r = req.apply_round([3, 4, 5], 3, 6)
        self.assertEqual(req.output_ids, [2, 3, 4])
        self.assertEqual(r["stop_reason"], "length")
        self.assertEqual(req.before, 3)
        self.assertTrue(self.state("r", [1], 2, 1).finished)
        self.assertTrue(self.state("r", [1], 2, 8, eos_ids=[2]).finished)

    def test_repeated_token_ids_keep_positional_identity(self):
        r = self.state("r", [1], 2, 10).apply_round([3, 4, 3, 4], 2, 4)
        self.assertEqual(r["committed_ids"], [3, 4, 4])
        self.assertEqual(r["accepted_ids"], [3, 4])
        self.assertEqual(r["first_rejected_id"], 3)
        self.assertEqual(r["discarded_suffix_ids"], [4])
        self.assertEqual(r["kv"]["target_rolled_back_positions"], 2)

    def test_invalid_inputs_do_not_partially_advance(self):
        req = self.state("r", [1, 2, 3], 4, 10)
        initial = req.kv_snapshot()
        for args in (
            ([5], 2, 6),
            ([5], True, 6),
            ([5], -1, 6),
            ([5, 6, 7, 8, 9, 10], 6, 12),
            ([-1], 0, 1),
            ([1], 0, text_config()["vocab_size"]),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                req.apply_round(*args)
            self.assertEqual(req.kv_snapshot(), initial)
            self.assertEqual(req.output_ids, [4])
