"""Pinned V1 worker-to-scheduler observations, independent of a CUDA runtime."""

import importlib.util
import json
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

from tests.test_ds41_cluster import args
from uni3sim_pro.ds41_probe import plan


class DSparkLaunchTest(unittest.TestCase):
    def test_paired_launch_changes_only_speculation_and_observer(self):
        for target, tp, status in [
            ("h100-sxm-80gb", 4, "unsupported"),
            ("h100-sxm-80gb", 8, "published_recipe"),
            ("h20-sxm-141gb", 4, "experimental"),
            ("h20-sxm-141gb", 8, "experimental"),
        ]:
            a = args(target, tp)
            a.dspark_k = 5
            with patch.dict("os.environ", {"UNI3SIM_DS41_JOURNAL": "observe.jsonl"}):
                manifest = plan(a)
            self.assertTrue(manifest["speculative_decoding"])
            self.assertEqual(manifest["full_model_status"], status)
            cmd = manifest["serve_argv"]
            self.assertEqual(
                json.loads(cmd[cmd.index("--speculative-config") + 1]),
                {
                    "method": "dspark",
                    "num_speculative_tokens": 5,
                    "draft_sample_method": "probabilistic",
                    "rejection_sample_method": "block",
                    "enable_adaptive_verification": False,
                },
            )
            self.assertIn("uni3sim_pro.dspark_scheduler.DSparkTraceScheduler", cmd)
            self.assertEqual(manifest["dspark_k"], 5)
            with patch.dict("os.environ", clear=True):
                self.assertNotIn("--scheduler-cls", plan(a)["serve_argv"])

    def test_decode_micro_primitives_only_for_enabled_spark(self):
        a = args()
        a.dspark_k = 5
        for op in (
            "dspark_context_projection",
            "dspark_markov_replicated",
            "dspark_context_wkv",
            "dspark_verify_greedy",
            "dspark_overwrite_suffix",
            "dspark_draft_router",
        ):
            self.assertIn(op, plan(a)["microbenchmarks"])
            self.assertNotIn(op, plan(args())["microbenchmarks"])


class ObservationTest(unittest.TestCase):
    def test_drafter_sidecar_distinguishes_skipped_chunk_and_finished_rows(self):
        import io
        import sys
        from pathlib import Path

        class Parent:
            def update_draft_token_ids(self, payload):
                return payload

        spec = importlib.util.spec_from_file_location(
            "uni3sim_pro._test_dspark_scheduler",
            Path(__file__).resolve().parents[1] / "uni3sim_pro/dspark_scheduler.py",
        )
        mod = importlib.util.module_from_spec(spec)
        with patch.dict(
            sys.modules, {"vllm.v1.core.sched.scheduler": NS(Scheduler=Parent)}
        ):
            spec.loader.exec_module(mod)
        obs = mod.DSparkTraceScheduler.__new__(mod.DSparkTraceScheduler)
        obs._raw = io.StringIO()
        obs._drafts = {}
        obs._seq = 6
        obs.requests = {
            k: NS(is_finished=lambda: False, is_prefill_chunk=chunk)
            for k, chunk in (("a", False), ("b", True))
        }
        rows = NS(req_ids=["a", "b", "finished"], draft_token_ids=[[3], [4], [5]])
        self.assertIs(obs.update_draft_token_ids(rows), rows)
        records = [json.loads(l) for l in obs._raw.getvalue().splitlines()]
        self.assertEqual(
            [r.get("eligible_for_next_verify") for r in records], [True, False, False]
        )
        self.assertEqual(
            [r.get("disposition") for r in records],
            ["next_verify", "partial_prefill", "terminal"],
        )
        self.assertEqual(obs._drafts, {"a": [3]})

    def setUp(self):
        self.assertIsNotNone(
            importlib.util.find_spec("uni3sim_pro.dspark_observer"),
            "missing DSpark observation adapter",
        )
        from uni3sim_pro.dspark_observer import capture_before, finish_batch

        self.capture_before = capture_before
        self.finish_batch = finish_batch

    def test_native_worker_order_pre_stop_ids_and_observed_target_rollback(self):
        so = NS(
            scheduled_new_reqs=[NS(req_id="prefill", num_computed_tokens=0)],
            scheduled_cached_reqs=NS(req_ids=["decode"], num_computed_tokens=[9]),
            preempted_req_ids=set(),
            num_scheduled_tokens={"decode": 4, "prefill": 3},
            scheduled_spec_decode_tokens={"decode": [41, 42, 43]},
        )
        out = NS(req_ids=["prefill", "decode"], sampled_token_ids=[[8], [41, 42, 77]])
        reqs = {
            "decode": NS(output_token_ids=[7], num_computed_tokens=13),
            "prefill": NS(output_token_ids=[], num_computed_tokens=3),
        }
        saved = self.capture_before(so, out, reqs, {"decode": [41, 42, 43, 44, 45]})
        out.sampled_token_ids[1].pop()
        dec = reqs.pop("decode")
        dec.output_token_ids.extend([41, 42])
        dec.num_computed_tokens = 11
        reqs["prefill"].output_token_ids.append(8)
        journal = self.finish_batch(saved)
        m, n = journal["members"]
        self.assertEqual(
            m,
            {
                "id": "decode",
                "before": 9,
                "scheduled": 4,
                "drafted_ids": [41, 42, 43, 44, 45],
                "proposed_ids": [41, 42, 43],
                "raw_sampled_ids": [41, 42, 77],
                "committed_ids": [41, 42],
                "kv_after": 11,
            },
        )
        self.assertEqual(n["committed_ids"], [8])
        self.assertEqual(n["drafted_ids"], [])

    def test_rejects_preempted_and_invalid_proposer_prefix(self):
        so = NS(
            scheduled_cached_reqs=NS(req_ids=["x"], num_computed_tokens=[4]),
            scheduled_new_reqs=[],
            preempted_req_ids={"x"},
            num_scheduled_tokens={"x": 2},
            scheduled_spec_decode_tokens={"x": [55]},
        )
        out = NS(req_ids=["x"], sampled_token_ids=[[55, 22]])
        reqs = {"x": NS(num_computed_tokens=6, output_token_ids=[9])}
        with self.assertRaisesRegex(ValueError, "preempt"):
            self.capture_before(so, out, reqs, {"x": [55]})
        so.preempted_req_ids.clear()
        with self.assertRaisesRegex(ValueError, "draft"):
            self.capture_before(so, out, reqs, {"x": [77]})

    def test_refuses_an_inconsistent_observed_kv_position(self):
        so = NS(
            scheduled_cached_reqs=NS(req_ids=["x"], num_computed_tokens=[4]),
            scheduled_new_reqs=[],
            preempted_req_ids=set(),
            num_scheduled_tokens={"x": 2},
            scheduled_spec_decode_tokens={"x": [55]},
        )
        req = NS(num_computed_tokens=6, output_token_ids=[9])
        pending = self.capture_before(
            so, NS(req_ids=["x"], sampled_token_ids=[[18]]), {"x": req}, {"x": [55]}
        )
        req.output_token_ids.append(18)
        with self.assertRaisesRegex(ValueError, "KV"):
            self.finish_batch(pending)
