import importlib
import importlib.util
import unittest
from typing import ClassVar


class ModelCase(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("uni3sim_pro.qwen4_model"))
        self.model = importlib.import_module("uni3sim_pro.qwen4_model")


class Geometry(ModelCase):
    def test_recurrent_and_conv_are_per_sequence_and_sharded(self):
        b = self.model.state_bytes([7, 2048], 8)
        self.assertEqual(b["gdn_recurrent"], 2 * 7864320)
        self.assertEqual(b["gdn_conv"], 2 * 184320)
        self.assertEqual(b["ple_conv"], 2 * 147456)
        self.assertEqual(b["total"], sum(v for k, v in b.items() if k != "total"))
        self.assertEqual(self.model.state_bytes([], 8)["total"], 0)

    def test_qsa_main_and_index_replicated_after_tp_exceeds_kv_heads(self):
        for tp in (4, 8):
            b = self.model.state_bytes([3, 5], tp)
            self.assertEqual(b["qsa_kv"], 8 * 1024 * 10)
            self.assertEqual(b["qsa_index"], 256 * 10)
            self.assertEqual(b["qsa_tail"], 4 * 256 * 10)

    def test_qsa_at_first_compression_and_budget_edges(self):
        expected = {
            3: (0, 3),
            4: (1, 4),
            2048: (512, 2048),
            2049: (512, 2049),
            2051: (512, 2051),
            2052: (513, 2048),
        }
        for visible, pair in expected.items():
            self.assertEqual(self.model.qsa_geometry(visible), pair)

    def test_real_checkpoint_hash_and_eos_history(self):
        ids = self.model.ngram_ids
        rows = ids([1, 2, 3], 2)
        self.assertEqual((len(rows), rows[0], rows[8]), (16, 1764879, 86709308))
        self.assertEqual(ids([7, 248044, 3], 2), ids([3], 0))
        self.assertNotEqual(ids([7, 248044], 1), ids([248044], 0))

    def test_invalid_context_tp_and_hash_input(self):
        for lengths, tp in (([-1], 8), ([1048577], 4), ([1], 3)):
            with self.assertRaises(ValueError):
                self.model.state_bytes(lengths, tp)
        with self.assertRaises(ValueError):
            self.model.ngram_ids([248320], 0)


class Timeline(ModelCase):
    requests: ClassVar = {"x": {"prompt_ids": [1, 2, 3, 4, 5], "output_ids": [6, 7]}}

    def setUp(self):
        super().setUp()
        self.assertTrue(hasattr(self.model, "step_work"))
        from uni3sim_pro.ds41_cli import RATES
        from uni3sim_pro.state_timeline import StateTimeline

        self.calendar = StateTimeline(8, RATES)

    def step(self, before, n, **opts):
        members = [{"id": "x", "before": before, "scheduled": n}]
        work = self.model.step_work(members, 8, requests=self.requests, **opts)
        g = self.calendar.new_step()
        self.model.graph_for(g, members, work)
        step = g.finish()
        return work, {e["name"]: e for e in step["events"]}

    def test_recurrence_and_partial_index_carry_across_chunk_boundary(self):
        _, first = self.step(0, 3)
        _, second = self.step(3, 2)
        _, third = self.step(5, 1)
        self.assertIn(first["L0.gdn"]["id"], second["L0.gdn"]["after"])
        self.assertIn(["x", "gdn_recurrent", 0, -1, 3], second["L0.gdn"]["reads"])
        self.assertIn(["x", "qsa_tail", 3, -1, 3], second["L3.qsa_publish"]["reads"])
        self.assertIn(["x", "qsa_index", 3, -1, 1], second["L3.qsa_publish"]["writes"])
        self.assertIn(second["L3.qsa_publish"]["id"], third["L3.qsa_select"]["after"])
        self.assertNotIn("lm_head", first)
        self.assertIn("lm_head", second)

    def test_pinned_host_owner_then_reduction_before_ple_and_each_collective(self):
        work, events = self.step(0, 5)
        self.assertEqual(sum(work["ngram"]["bytes_by_rank"]), 5 * 4096)
        host = events["ngram_lookup"]
        self.assertEqual(host["host_bytes"], 20480)
        self.assertIn(host["id"], events["L1.ple_reduce"]["after"])
        self.assertIn(events["L1.ple_reduce"]["id"], events["L1.ple"]["after"])
        fabric = [e for e in events.values() if e["resource"] == "fabric"]
        self.assertEqual(len(fabric), 1 + 1 + 40 * 2 + 1)
        self.assertEqual(
            sum(e["logical_tx_bytes"] for e in fabric),
            work["bytes_by_op"]["tp_collective"],
        )
        self.assertEqual(events["L3.qsa_attention"]["hbm_bytes"], 15 * 8 * 1024)

    def test_host_prefetch_waits_for_embedding_but_can_overlap_first_decoder_layer(
        self,
    ):
        _, ev = self.step(0, 3)
        self.assertIn(ev["embedding_reduce"]["id"], ev["ngram_lookup"]["after"])
        self.assertEqual(
            ev["ngram_lookup"]["start_ns"], ev["L0.hc_attention"]["start_ns"]
        )

    def test_device_lookup_starts_at_ple_layer(self):
        _, ev = self.step(0, 3, ngram_placement="device")
        self.assertIn(ev["L0.moe_reduce"]["id"], ev["ngram_lookup"]["after"])

    def test_device_placement_replaces_host_bytes(self):
        work, events = self.step(0, 3, ngram_placement="device")
        self.assertEqual(work["bytes_by_op"]["ngram_device"], 12288)
        self.assertEqual(events["ngram_lookup"]["resource"], "gpu")

    def test_fixed_routes_reuse_expert_weights_and_reject_duplicates(self):
        routes = {
            "x": {str(i): {str(j): list(range(8)) for j in range(40)} for i in range(6)}
        }
        work, events = self.step(0, 5, routes=routes)
        self.assertEqual(work["routing"]["source"], "provided")
        self.assertEqual(events["L0.moe"]["meta"]["unique_experts"], 8)
        routes["x"]["5"]["22"] = [0] * 8
        with self.assertRaisesRegex(ValueError, "expert"):
            self.step(5, 1, routes=routes)


class Replay(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(importlib.util.find_spec("uni3sim_pro.qwen4_cli"))
        from uni3sim_pro import qwen4_cli

        self.cli = qwen4_cli
        self.data = self.cli.smoke_input()

    def test_same_arrivals_and_logical_state_conserved_under_rescheduling(self):
        from uni3sim_pro.ds41_cli import smoke_input

        self.assertEqual(self.data["requests"], smoke_input()["requests"])
        report = self.cli.simulate(self.data, 8)
        self.assertFalse(report["hardware_run_performed"])
        self.assertIsNotNone(report["first_shape_difference"])
        self.assertGreaterEqual(len(report["free_minus_fixed"]), 3)
        self.assertFalse(report["assumptions"]["mtp"])
        for branch in (report["fixed"], report["free"]):
            self.assertEqual(
                branch["steps"][-1]["resource_timeline"]["live_state_keys"], 0
            )
            count = sum(s["work"]["sampled_rows"] for s in branch["steps"])
            self.assertEqual(count, 8)
            self.assertEqual(
                sum(s["work"]["bytes_by_op"]["ngram_host"] for s in branch["steps"]),
                22 * 4096,
            )

    def test_reject_multimodal_and_mtp(self):
        from copy import deepcopy

        for patch in (
            {"modality": "image"},
            {"speculative_tokens": 1},
            {"mtp": True},
            {"revision": "main"},
            {"speculative_config": {"method": "mtp"}},
        ):
            with self.assertRaises(ValueError):
                self.cli.simulate({**self.data, **patch}, 8)
        data = deepcopy(self.data)
        data["requests"][0]["prompt_ids"][0] = 248056
        with self.assertRaisesRegex(ValueError, "text"):
            self.cli.simulate(data, 8)

    def test_cli_exported_schedule_reprices_same_tokens(self):
        import argparse
        import json
        import tempfile
        from pathlib import Path

        cli = argparse.ArgumentParser()
        self.cli.configure(cli.add_subparsers())
        with tempfile.TemporaryDirectory() as root:
            trace, first, again = (
                str(Path(root) / s) for s in ["trace.json", "a.json", "b.json"]
            )
            self.cli.execute(
                cli.parse_args(
                    [
                        "qwen4",
                        "smoke",
                        "--resource-timeline",
                        "--trace-out",
                        trace,
                        "--out",
                        first,
                    ]
                )
            )
            self.cli.execute(
                cli.parse_args(
                    [
                        "qwen4",
                        "replay",
                        "--trace",
                        trace,
                        "--ngram-placement",
                        "device",
                        "--out",
                        again,
                    ]
                )
            )
            a, b = (json.loads(Path(s).read_text()) for s in [first, again])
            self.assertEqual(a["schedule_sha256"], b["schedule_sha256"])
            self.assertEqual(b["assumptions"]["ngram_placement"], "device")
