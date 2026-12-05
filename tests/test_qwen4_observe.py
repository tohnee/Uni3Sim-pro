"""CPU worker binding, range checks and cross-rank ledger validation."""

import copy
import unittest
from types import SimpleNamespace

from uni3sim_pro.qwen4_model import text_config

QSA = [i for i, k in enumerate(text_config()["layer_types"]) if k != "linear_attention"]


class Tensor:
    def __init__(self, data):
        self.data = data

    def detach(self):
        return self

    def __getitem__(self, idx):
        return Tensor(self.data[idx])

    def clone(self):
        return Tensor(copy.deepcopy(self.data))

    def cpu(self):
        return self

    def tolist(self):
        return self.data


class Indexer:
    def register_forward_hook(self, callback):
        self.cb = callback

    def call(self, tensor, positions):
        self.cb(self, (None, positions, tensor), (tensor, None))


class Router:
    capture_fn = None

    def set_capture_fn(self, fn):
        self.capture_fn = fn


class Model:
    def __init__(self):
        self.router = Router()
        self.idx = Indexer()

    def named_modules(self):
        yield "language_model.model.layers.3.self_attn.indexer", self.idx
        yield (
            "language_model.model.layers.0.mlp.experts",
            SimpleNamespace(router=self.router),
        )
        yield "visual.blocks.3.indexer", Indexer()


def blocks(*ids):
    return [*ids] + [-1] * (512 - len(ids))


class WorkerTest(unittest.TestCase):
    def setUp(self):
        from uni3sim_pro.qwen4_observe import install_qwen

        self.m = Model()
        self.seen = []
        self.m.router.set_capture_fn(self.seen.append)
        self.handle = install_qwen(self.m)
        self.members = [
            {"id": "d", "before": 7, "scheduled": 1},
            {"id": "p", "before": 0, "scheduled": 1},
        ]

    def test_hook_clones_output_at_creation_and_keeps_row_order(self):
        self.m.idx.call(Tensor([[88]]), Tensor([9]))
        self.handle.begin()
        target = Tensor([blocks(1, 0), blocks()])
        self.m.idx.call(target, Tensor([[7, 0]] * 3))
        target.data[0][0] = 3
        route = Tensor([list(range(8)), list(reversed(range(8)))])
        self.m.router.capture_fn(route)
        self.assertEqual(self.seen, [route])
        route.data[0][0] = 60
        data = self.handle.finish(self.members)["observations"]
        self.assertEqual(data["qsa"], {"3": [[1, 0], []]})
        self.assertEqual(data["moe"]["0"][0], list(range(8)))
        self.assertEqual(data["missing_layers"]["qsa"], QSA[1:])
        self.assertEqual(data["status"], "incomplete")
        self.handle.begin()
        self.assertFalse(self.handle.finish(self.members)["observations"]["qsa"])

    def test_unaligned_or_noncausal_selection_never_published(self):
        for vals, positions in (
            ([1, 0], [0, 7]),
            ([1, 2], [7, 0]),
            ([1, 1], [7, 0]),
            ([1, -1, 0], [7, 0]),
            ([-2], [7, 0]),
        ):
            with self.subTest(vals=vals):
                self.handle.begin()
                self.m.idx.call(Tensor([blocks(*vals), blocks()]), Tensor(positions))
                with self.assertRaises(ValueError):
                    self.handle.finish(self.members)

    def test_unaligned_or_invalid_expert_rejected(self):
        for rows in ([[0] * 8] * 2, [[256, *range(7)]] * 2, [[0, 1]], [list(range(8))]):
            self.handle.begin()
            self.m.router.capture_fn(Tensor(rows))
            with self.assertRaises(ValueError):
                self.handle.finish(self.members)

    def test_repeated_layer_in_one_forward_is_ambiguous(self):
        self.handle.begin()
        self.m.idx.call(Tensor([blocks()]), Tensor([0]))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.m.idx.call(Tensor([blocks()]), Tensor([0]))

    def test_raw_observation_preserves_nonmaximal_count_for_diagnosis(self):
        self.handle.begin()
        self.m.idx.call(Tensor([blocks(0)]), Tensor([7]))
        row = self.handle.finish(self.members[:1])["observations"]
        self.assertEqual(row["qsa"]["3"][0], [0])

    def test_monolithic_supported_sink_callback(self):
        from uni3sim_pro.qwen4_observe import install_qwen

        fused = SimpleNamespace(
            moe_config=object(), supports_routing_replay_capture=lambda: True
        )
        runner = SimpleNamespace(
            router=Router(),
            routed_experts=SimpleNamespace(),
            _quant_method=SimpleNamespace(
                is_monolithic=True,
                moe_kernel=SimpleNamespace(impl=SimpleNamespace(fused_experts=fused)),
            ),
        )
        model = SimpleNamespace(
            named_modules=lambda: [("layers.2.mlp.experts", runner)]
        )
        h = install_qwen(
            model, sink_factory=lambda c, fn: SimpleNamespace(capture_fn=fn)
        )
        h.begin()
        runner.routed_experts.routing_sink.capture_fn(Tensor([list(range(8))]))
        data = h.finish(self.members[:1])["observations"]
        self.assertEqual(data["moe"], {"2": [list(range(8))]})


def joined():
    from tests.qwen4_observe_fixture import make_observations
    from uni3sim_pro.qwen4_cli import smoke_input

    data = smoke_input()
    meta = {k: data[k] for k in ("model", "revision")}
    meta.update(session_id="paired", world_size=8)
    data.update(meta)
    rows = []
    for i, s in enumerate(data["steps"]):
        m = s["members"]
        obs = make_observations(m)
        rev = make_observations(m[::-1])
        rows.append(
            [
                dict(
                    **meta,
                    source_kind="cpu_fixture",
                    batch_index=2 + i,
                    rank=r,
                    runner_members=m[::-1] if r % 2 else m,
                    observations=copy.deepcopy(rev if r % 2 else obs),
                )
                for r in range(8)
            ]
        )
    return data, rows


class EnrichTest(unittest.TestCase):
    def setUp(self):
        from uni3sim_pro.qwen4_observe import enrich_qwen

        self.enrich = enrich_qwen

    def test_canonicalizes_actual_rows_and_preserves_rank_agreed_ledger(self):
        trace, ranks = joined()
        data, summary = self.enrich(trace, ranks)
        self.assertNotIn("routes", trace)
        self.assertEqual(data["routes"]["long"]["9"]["17"], list(range(26, 34)))
        self.assertEqual(data["qsa_blocks"]["long"]["9"]["3"], [0, 1])
        self.assertEqual(summary["source_kind"], "cpu_fixture")
        self.assertEqual(summary["status"], "complete")
        self.assertEqual(summary["qsa"]["rows"], 8 * 22 * 10)
        self.assertEqual(summary["moe"]["rows"], 8 * 22 * 40)

    def test_cardinality_shortfall_counted_even_when_ids_agree(self):
        trace, ranks = joined()
        for rank in ranks[0]:
            rank["observations"]["qsa"]["3"][3] = []
        data, summary = self.enrich(trace, ranks)
        self.assertEqual(data["qsa_blocks"]["long"]["3"]["3"], [])
        self.assertEqual(summary["qsa"]["cardinality_mismatches"], 8)
        self.assertEqual(summary["qsa"]["first_cardinality_mismatch"]["position"], 3)

    def test_ledger_is_rejected_independently_for_missing_or_different_sets(self):
        trace, ranks = joined()
        ranks[0][1]["observations"]["moe"]["0"][0][0] = 11
        data, summary = self.enrich(trace, ranks)
        self.assertNotIn("routes", data)
        self.assertIn("qsa_blocks", data)
        self.assertEqual(summary["status"], "incomplete")
        self.assertEqual(summary["moe"]["first_rank_mismatch"]["rank"], 1)
        obs = ranks[0][1]["observations"]
        obs["qsa"].pop("3")
        obs["status"] = "incomplete"
        obs["missing_layers"]["qsa"] = [3]
        data, summary = self.enrich(trace, ranks)
        self.assertNotIn("qsa_blocks", data)
        self.assertEqual(summary["qsa"]["missing_layer_batches"], 1)

    def test_order_only_disagreement_keeps_equal_working_set(self):
        trace, ranks = joined()
        ranks[0][1]["observations"]["moe"]["0"][0].reverse()
        data, summary = self.enrich(trace, ranks)
        self.assertIn("routes", data)
        self.assertEqual(summary["moe"]["order_only_mismatches"], 1)

    def test_absent_observations_or_unbound_order_not_counted_as_complete(self):
        for key in ("runner_members", "observations"):
            trace, ranks = joined()
            del ranks[0][0][key]
            data, summary = self.enrich(trace, ranks)
            self.assertNotIn("routes", data)
            self.assertNotIn("qsa_blocks", data)
            self.assertEqual(summary["status"], "incomplete")

    def test_reject_stale_or_invalid_observations(self):
        for k, v in (
            ("rank", 1),
            ("session_id", "old"),
            ("source_kind", "cuda_events"),
            ("model", "y"),
            ("batch_index", 1),
        ):
            trace, ranks = joined()
            ranks[0][0][k] = v
            with self.subTest(k=k), self.assertRaises(ValueError):
                self.enrich(trace, ranks)
        trace, ranks = joined()
        ranks[0][0]["observations"]["qsa"]["3"][0] = [0]
        with self.assertRaises(ValueError):
            self.enrich(trace, ranks)

    def test_conditional_replay_consumes_observed_sets_on_both_schedules(self):
        from uni3sim_pro.qwen4_cli import simulate

        trace, ranks = joined()
        # Every rank agreed on no full blocks for this query. The nominal
        # geometry would access the first four positions plus the causal tail.
        for rank in ranks[0]:
            rank["observations"]["qsa"]["3"][3] = []
        # Eliminate route diversity for the first MoE layer.
        for batch in ranks:
            for rank in batch:
                rows = rank["observations"]["moe"]["0"]
                rows[:] = [list(range(8)) for _ in rows]
        data, _ = self.enrich(trace, ranks)
        base = simulate(trace, 8)
        obs = simulate(data, 8)
        for mode in ("fixed", "free"):

            def event(report, name, mode=mode):
                events = report[mode]["steps"][0]["resource_timeline"]["events"]
                return next(e for e in events if e["name"] == name)

            cur = event(obs, "L3.qsa_attention")
            self.assertEqual(
                event(base, "L3.qsa_attention")["meta"]["attended_tokens"] - 4,
                cur["meta"]["attended_tokens"],
            )
            self.assertEqual(event(obs, "L0.moe")["meta"]["unique_experts"], 8)
        self.assertEqual(
            obs["rank_observation_provenance"]["source_kind"], "cpu_fixture"
        )
        self.assertIn("conditional", obs["assumptions"]["rank_observation_policy"])

    def test_replay_rejects_stale_provenance_and_different_world(self):
        from uni3sim_pro.qwen4_cli import simulate

        data, _ = self.enrich(*joined())
        with self.assertRaises(ValueError):
            simulate(data, 4, fixed=False)
        data["qsa_blocks"]["long"]["3"]["3"] = []
        with self.assertRaisesRegex(ValueError, "provenance"):
            simulate(data, 8)

    def test_rank_agreed_usage_is_counted_once_per_phase_and_layer(self):
        _data, report = self.enrich(*joined())
        q = report["qsa"]["by_phase_layer"]
        m = report["moe"]["by_phase_layer"]
        self.assertEqual(q["prefill"]["3"]["token_rows"], 17)
        self.assertEqual(q["decode"]["3"]["token_rows"], 5)
        # 3rd layer, 9-token long (8 block reads) and 5-token later (2).
        self.assertEqual(q["prefill"]["3"]["selected_blocks"], 10)
        self.assertEqual(m["decode"]["7"]["assignments"], 5 * 8)
        self.assertEqual(sum(m["prefill"]["7"]["expert_histogram"].values()), 17 * 8)
        self.assertEqual(m["prefill"]["7"]["active_experts"], 16)


class MetadataTest(unittest.TestCase):
    def setUp(self):
        from uni3sim_pro.qwen4_observe import install_qwen

        self.m = Model()
        self.handle = install_qwen(self.m)
        self.members = [
            {"id": "a", "before": 7, "scheduled": 1},
            {"id": "b", "before": 7, "scheduled": 1},
        ]

    def call(self, mapping, positions):
        raw = SimpleNamespace(
            logical_positions=Tensor([7, 7]),
            token_to_req=Tensor(mapping),
            num_actual_tokens=2,
        )
        self.m.idx._metadata = lambda: (raw, raw)
        self.handle.begin()
        self.m.idx.call(Tensor([blocks(0), blocks(1)]), Tensor(positions))
        return self.handle.finish(self.members)["observations"]

    def test_wrong_token_to_request_mapping_detected_for_identical_positions(self):
        with self.assertRaisesRegex(ValueError, "request mapping"):
            self.call([1, 0], [7, 7])

    def test_uses_actual_metadata_logical_positions(self):
        obs = self.call([0, 1], [11, 11])
        self.assertEqual(obs["qsa"]["3"], [[0], [1]])
        self.assertEqual(obs["qsa_row_binding"]["3"], "logical_positions+token_to_req")
