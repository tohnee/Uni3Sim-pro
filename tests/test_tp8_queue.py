import unittest
from types import SimpleNamespace

from tests.rank_loopback_workers import _Scheduler


class FixtureTest(unittest.TestCase):
    def test_http_handler_owns_decision_and_queue_tracks_its_order(self):
        s = _Scheduler()
        s.init_queue(32, 3)
        s.admit("a", 8, 2)
        s.admit("b", 3, 1)
        self.assertEqual([r.request_id for r in s.waiting], ["a", "b"])
        self.assertEqual(s.max_num_active_reqs, 3)
        for rid, n in (("b", 3), ("a", 8), ("a", 1)):
            out = SimpleNamespace(num_scheduled_tokens={rid: n})
            self.assertIs(s.schedule(out), out)
            if rid == "b":
                self.assertEqual([r.request_id for r in s.waiting], ["a"])
                self.assertEqual(s.running, [s.requests["b"]])
            s.update_from_output(out, None)
        self.assertEqual(s.running, [])
        self.assertEqual(s.requests, {})


class CaptureTest(unittest.TestCase):
    def test_snapshot_is_captured_before_schedule_mutates_queue_across_warmup(self):
        import json
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        from uni3sim_pro.rank_launch import RankSchedulerMixin

        class Obs(RankSchedulerMixin, _Scheduler):
            model = SimpleNamespace(MODEL="fixture", REVISION="rev")
            vllm_config = SimpleNamespace(
                parallel_config=SimpleNamespace(tensor_parallel_size=8)
            )
            journal_env = "UNI3SIM_QWEN4_JOURNAL"

        s = Obs()
        s.init_queue(10, 2)
        s.scheduler_config.max_num_batched_tokens = 16
        s.scheduler_config.long_prefill_token_threshold = 4
        s.adaptive_long_prefill_threshold = True
        s.current_step = 25
        s.need_mamba_block_aligned_split = True

        def advance(key, n):
            out = SimpleNamespace(
                num_scheduled_tokens={key: n},
                scheduled_spec_decode_tokens={},
                scheduled_new_reqs=[SimpleNamespace(req_id=key, num_computed_tokens=0)],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=[], num_computed_tokens=[]
                ),
                preempted_req_ids=[],
            )
            s.schedule(out)
            s.update_from_output(out, None)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                UNI3SIM_QWEN4_JOURNAL=str(Path(tmp) / "journal"),
                UNI3SIM_QWEN4_SESSION_ID="t",
            ),
        ):
            s.admit("warm", 1, 1)
            advance("warm", 1)
            s.admit("w-a", 7, 2)
            s.admit("w-b", 3, 2)
            s.requests["w-b"].priority = -1
            advance("w-b", 3)
            warm, b = map(
                json.loads,
                (Path(tmp) / "scheduler-batches.jsonl").read_text().splitlines(),
            )
        q = b["decision_queue"]
        self.assertEqual(warm["decision_queue"]["effective_prefill_threshold"], 0)
        self.assertEqual(q["policy"], "http_handler")
        self.assertEqual(q["running"], [])
        self.assertEqual([r["id"] for r in q["waiting"]], ["w-a", "w-b"])
        self.assertEqual(q["waiting"][1]["priority"], -1)
        self.assertEqual(q["waiting"][1]["before"], 0)
        self.assertEqual(q["waiting"][1]["tokens"], 3)
        self.assertEqual(q["effective_prefill_threshold"], 8)
        self.assertEqual(q["scheduled_limit"], 10)
        self.assertEqual(q["input_limit"], 16)
        self.assertEqual(q["active_cap"], 2)
        self.assertEqual(q["runner_cap"], 2)
        self.assertTrue(q["mamba_alignment_enabled"])
        self.assertEqual(q["native_step_before"], 25)
        self.assertEqual(
            q["after_counts"],
            {
                "running": 1,
                "waiting": 1,
                "kv_holding_waiting": 0,
                "async_kv_waiting": 0,
            },
        )
        self.assertEqual(q["used"], 3)
        self.assertEqual(q["scheduled_left"], 7)
        self.assertEqual(q["input_left"], 13)
        self.assertLessEqual(b["schedule_begin_ns"], q["snapshot_end_ns"])
        self.assertLessEqual(q["snapshot_end_ns"], b["schedule_ns"])

    def test_active_admission_snapshot_includes_alternate_queues(self):
        from uni3sim_pro.tp8_queue import snapshot

        s = _Scheduler()
        s.init_queue(256, 4)
        for rid in ("x", "y", "z", "w"):
            s.admit(rid, 4, 2)
        s.running = [s.waiting.pop(0)]
        s.kv_holding_waiting = [s.waiting.pop(0)]
        s.async_kv_waiting = [s.waiting.pop(0)]
        s.deferred_waiting = [s.waiting[0]]
        self.assertIsNone(snapshot(s))
        s._rank_admissions = [{"id": "w"}]
        q = snapshot(s)
        self.assertEqual(q["running"][0]["id"], "x")
        self.assertEqual(q["kv_holding_waiting"][0]["id"], "y")
        self.assertEqual(q["async_kv_waiting"][0]["id"], "z")
        self.assertEqual(q["deferred_ids"], ["w"])


def case(*, budget=32, slots=4, parts=(5,), policy="FCFS"):
    from uni3sim_pro.tp8_queue import snapshot

    s = _Scheduler()
    s.init_queue(budget, slots)
    ids = {"a": "eng-a", "b": "eng-b"}
    trace = {
        "requests": [
            {"id": k, "at_ns": 0, "prompt_ids": [1] * n, "output_ids": [2, 3]}
            for k, n in zip(ids, (5, 9), strict=True)
        ]
    }
    for r in trace["requests"]:
        s.admit(ids[r["id"]] + "-0", len(r["prompt_ids"]), 2)
    q = snapshot(s)
    q.update(
        used=sum(parts),
        input_left=budget - sum(parts),
        scheduled_left=budget - sum(parts),
        policy=policy,
        snapshot_end_ns=120,
        throttle_prefills=False,
    )
    chosen = [
        {"id": r["id"], "before": 0, "scheduled": n}
        for r, n in zip(q["waiting"], parts)
    ]
    b = {
        "schedule_begin_ns": 105,
        "schedule_ns": 150,
        "batch_index": 9,
        "members": chosen,
        "decision_queue": q,
    }
    return b, ids, trace, {"budget": 32, "cap": 4}, 100


class DiagnosisTest(unittest.TestCase):
    def test_partial_first_prefill_explained_by_lower_real_token_budget(self):
        from uni3sim_pro.tp8_queue import diagnose

        x = diagnose(*case(budget=8, parts=(5, 3)))
        self.assertEqual(x["reason"], "observed_limits_explain_shape")
        self.assertEqual(x["snapshot_ns"], 15)
        self.assertEqual(x["observed_start_ns"], 5)
        self.assertTrue(x["token_budget_exhausted"])
        self.assertFalse(x["sequence_cap_exhausted"])
        self.assertEqual(x["live_limits"], {"budget": 8, "cap": 4})
        self.assertEqual(x["queue_with_replay_limits"], [["a", 0, 5], ["b", 0, 9]])
        self.assertEqual(x["queue_with_native_limits"], [["a", 0, 5], ["b", 0, 3]])

    def test_active_slots_distinguished_from_token_budget(self):
        from uni3sim_pro.tp8_queue import diagnose

        args = case(slots=1)
        x = diagnose(*args)
        self.assertTrue(x["sequence_cap_exhausted"])
        self.assertFalse(x["token_budget_exhausted"])
        self.assertEqual(x["unselected"], ["b"])
        self.assertEqual(x["reason"], "observed_limits_explain_shape")

    def test_handler_policy_explains_unconsumed_budget_and_explicit_threshold_explains_cap(
        self,
    ):
        from uni3sim_pro.tp8_queue import diagnose

        x = diagnose(*case(policy="http_handler"))
        self.assertEqual(x["reason"], "http_handler_single_request")
        self.assertEqual(x["queue_with_replay_limits"], [["a", 0, 5], ["b", 0, 9]])
        args = case(parts=(2, 2))
        args[0]["decision_queue"]["effective_prefill_threshold"] = 2
        self.assertEqual(diagnose(*args)["reason"], "observed_chunking_explains_shape")
        args = case(budget=8)
        args[0]["decision_queue"]["chunked_prefill"] = False
        self.assertEqual(diagnose(*args)["reason"], "observed_chunking_explains_shape")

    def test_actually_observed_priority_queue_order_preserved(self):
        from uni3sim_pro.tp8_queue import diagnose

        args = case(policy="PRIORITY", slots=1)
        q = args[0]["decision_queue"]
        q["waiting"].reverse()
        q["waiting"][0]["priority"] = -3
        q.update(used=9, input_left=23, scheduled_left=23)
        args[0]["members"] = [{"id": "eng-b-0", "before": 0, "scheduled": 9}]
        x = diagnose(*args)
        self.assertEqual([r["id"] for r in x["snapshot"]["waiting"]], ["b", "a"])
        self.assertEqual(x["queue_with_native_limits"], [["b", 0, 9]])

    def test_legacy_partial_and_unexplained(self):
        from uni3sim_pro.tp8_queue import diagnose

        args = case()
        self.assertEqual(diagnose(*args)["reason"], "unexplained_selection")
        args[0]["decision_queue"]["waiting"][1]["status"] = "WAITING_FOR_INPUT"
        self.assertEqual(diagnose(*args)["status"], "unknown")
        del args[0]["decision_queue"]
        self.assertEqual(diagnose(*args)["reason"], "queue_not_captured")

    def test_tampered_limits_or_snapshot_leave_no_valid_diagnosis(self):
        from uni3sim_pro.tp8_queue import diagnose

        for key, val in [
            ("used", 6),
            ("scheduled_left", 40),
            ("input_left", 19),
            ("scheduled_limit", 1),
            ("snapshot_end_ns", 190),
            ("runner_cap", 0),
        ]:
            args = case()
            args[0]["decision_queue"][key] = val
            with self.subTest(key=key), self.assertRaises(ValueError):
                diagnose(*args)
        args = case()
        args[0]["decision_queue"]["waiting"].pop(0)
        with self.assertRaises(ValueError):
            diagnose(*args)
