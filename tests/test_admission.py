import json
import os
import tempfile
import unittest
from pathlib import Path
from time import monotonic_ns
from types import SimpleNamespace
from unittest.mock import patch

from tests.test_rank_cluster import Native, scheduler_output
from uni3sim_pro.rank_launch import RankSchedulerMixin


class Queue(Native):
    def __init__(self):
        self.requests = {}

    def _enqueue_waiting_request(self, request):
        if request.request_id == "bad":
            raise RuntimeError("rejected")
        request.entered_ns = monotonic_ns()
        return request

    def add_request(self, request):
        result = self._enqueue_waiting_request(request)
        self.requests[request.request_id] = request
        return result


class Observer(RankSchedulerMixin, Queue):
    pass


class HookTest(unittest.TestCase):
    def test_initial_successful_enqueue_only_and_flush_after_first_nonempty_batch(self):
        scheduler = Observer()
        req = SimpleNamespace(request_id="a")
        with (
            tempfile.TemporaryDirectory() as root,
            patch.dict(
                os.environ,
                UNI3SIM_DS41_SESSION_ID="test",
                UNI3SIM_DS41_JOURNAL=str(Path(root) / "scheduler.jsonl"),
            ),
        ):
            self.assertIs(scheduler.add_request(req), req)
            entered = req.entered_ns
            scheduler._enqueue_waiting_request(req)  # resumed, already known
            with self.assertRaises(RuntimeError):
                scheduler.add_request(SimpleNamespace(request_id="bad"))
            for ids in [(), ("a",), ("a",)]:
                output = scheduler.schedule(scheduler_output(ids))
                scheduler.update_from_output(output, None)
            a, b = map(
                json.loads,
                (Path(root) / "scheduler-batches.jsonl").read_text().splitlines(),
            )
        self.assertIn("admissions", a)
        self.assertEqual(len(a["admissions"]), 1)
        first = a["admissions"][0]
        self.assertEqual(first["id"], "a")
        self.assertLessEqual(first["enqueue_begin_ns"], entered)
        self.assertLessEqual(entered, first["admitted_ns"])
        self.assertLessEqual(first["admitted_ns"], a["schedule_begin_ns"])
        self.assertEqual(b["admissions"], [])


def workload(cli):
    src = cli.smoke_input()
    src["requests"] = [
        {
            "id": "a",
            "at_ns": 10,
            "scheduled_at_ns": 0,
            "prompt_ids": [11],
            "output_ids": [13, 14],
        }
    ]
    src["steps"] = [
        {"members": [{"id": "a", "before": i, "scheduled": 1}]} for i in range(2)
    ]
    return src


class ReplayTest(unittest.TestCase):
    def setUp(self):
        from importlib import util

        self.assertIsNotNone(
            util.find_spec("uni3sim_pro.admission"), "missing admission replay"
        )
        from uni3sim_pro.admission import simulate_admitted

        self.run_admitted = simulate_admitted

    def test_eligibility_lag_affects_ttft_in_both_views_without_rewriting_issues(self):
        from uni3sim_pro import ds41_cli, qwen4_cli

        for cli in (ds41_cli, qwen4_cli):
            src = workload(cli)
            base = cli.simulate(src, 8, resource_timeline=True)
            lag = 1_000_000
            r = self.run_admitted(cli, src, 8, {"a": lag}, resource_timeline=True)
            self.assertEqual(r["workload_sha256"], base["workload_sha256"])
            self.assertNotEqual(r["native_stream_sha256"], base["native_stream_sha256"])
            for mode in ("fixed", "free"):
                self.assertEqual(r[mode]["steps"][0]["start_ns"], lag + 10)
                self.assertEqual(r[mode]["trace"]["requests"][0]["issue_ns"], 10)
                for p in ("inferencex", "mlperf-server"):
                    after, before = r[mode]["scores"][p], base[mode]["scores"][p]
                    self.assertEqual(after["p90_ttft_ns"] - before["p90_ttft_ns"], lag)
                    self.assertEqual(after["p90_tpot_ns"], before["p90_tpot_ns"])
                    self.assertLess(after["output_tok_s"], before["output_tok_s"])

    def test_reordered_enqueue_uses_admission_order_and_can_eliminate_divergence(self):
        from uni3sim_pro import qwen4_cli

        src = workload(qwen4_cli)
        src["requests"][0]["output_ids"] = [13]
        src["requests"].append({**src["requests"][0], "id": "b", "at_ns": 11})
        src["steps"] = [
            {"members": [{"id": i, "before": 0, "scheduled": 1}]} for i in ("b", "a")
        ]
        base = qwen4_cli.simulate(src, 8)
        self.assertEqual(base["first_shape_difference"]["index"], 0)
        r = self.run_admitted(qwen4_cli, src, 8, {"a": 10_000_000, "b": 0})
        self.assertIsNone(r["first_shape_difference"])
        self.assertEqual(r["free"]["steps"][0]["members"][0]["id"], "b")
        self.assertEqual(r["free"]["trace"]["final_query_id"], "b")
        self.assertEqual(r["free"]["steps"][1]["start_ns"], 10_000_010)
        src.pop("steps")
        p = self.run_admitted(qwen4_cli, src, 8, {"a": 10_000_000, "b": 0}, fixed=False)
        self.assertEqual(r["free"]["scores"], p["free"]["scores"])

    def test_missing_extra_negative_or_noninteger_delay_is_invalid(self):
        from uni3sim_pro import qwen4_cli

        for bad in (None, {}, {"a": -1}, {"a": True}, {"a": 0, "b": 1}):
            with self.assertRaises(ValueError):
                self.run_admitted(qwen4_cli, workload(qwen4_cli), 8, bad)


def ej(wire, stamp):
    return {"id": wire, "enqueue_begin_ns": stamp - 1, "admitted_ns": stamp}


def batch(i, stamp, wire, *adms):
    return {
        "batch_index": i,
        "schedule_begin_ns": stamp,
        "members": [{"id": wire}],
        "admissions": list(adms),
    }


class MergeTest(unittest.TestCase):
    def setUp(self):
        from uni3sim_pro import admission

        self.assertTrue(hasattr(admission, "join"), "missing admission join")
        self.join = admission.join
        self.ids = {"a": "cmp-a", "b": "cmp-b"}
        self.issues = {"a": 1, "b": 2}
        self.rows = [
            batch(0, 90, "warmup", ej("warmup", 89)),
            batch(1, 120, "cmp-a-0", ej("cmp-a-0", 110), ej("cmp-b-0", 113)),
            batch(2, 140, "cmp-b-0"),
        ]

    def test_initial_enqueue_may_precede_other_members_first_schedule(self):
        a, b = self.join(self.rows, self.ids, self.issues, 100)
        self.assertEqual(a["id"], "a")
        self.assertEqual(b["id"], "b")
        self.assertEqual(b["admitted_ns"], 13)
        self.assertEqual(b["lag_ns"], 11)
        self.assertEqual(b["queue_ns"], 27)
        self.assertEqual(b["first_worker_batch_index"], 2)
        self.assertEqual(b["enqueue_begin_ns"], 12)

    def test_no_admissions_key_means_legacy_but_partial_invalid(self):
        del self.rows[0]["admissions"]
        with self.assertRaises(ValueError):
            self.join(self.rows, self.ids, self.issues, 100)
        for row in self.rows[1:]:
            del row["admissions"]
        self.assertIsNone(self.join(self.rows, self.ids, self.issues, 100))

    def test_reject_duplicate_missing_misbound_control_and_inverted_times(self):
        for records in (
            [ej("cmp-a-0", 110)],
            [ej("cmp-a-0", 107), ej("cmp-a-0", 110), ej("cmp-b-0", 113)],
            [ej("cmp-a-1", 110), ej("cmp-b-0", 113)],
            [ej("cmp-a-0", 101), ej("cmp-b-0", 113)],
            [ej("cmp-a-0", 113), ej("cmp-b-0", 110)],
            [ej("cmp-a-0", 110), ej("cmp-b-0", 121)],
            [ej("cmp-a-0", 110), ej("cmp-b-0", 113), ej("external", 115)],
        ):
            self.rows[1]["admissions"] = records
            with self.subTest(records=records), self.assertRaises(ValueError):
                self.join(self.rows, self.ids, self.issues, 100)

    def test_one_client_cannot_match_two_scheduler_ids(self):
        self.rows.append(batch(3, 170, "cmp-a-1", ej("cmp-a-1", 161)))
        with self.assertRaises(ValueError):
            self.join(self.rows, self.ids, self.issues, 100)


class SessionTest(unittest.TestCase):
    def test_decomposes_fixed_first_batch_and_includes_admitted_counterfactual(self):
        from tests.test_rank_analysis import disk
        from uni3sim_pro.rank_analysis import analyze_session

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            disk(root)
            r0 = analyze_session(folder)
            self.assertNotIn("admission", r0)
            sched = root / "observed" / "scheduler-batches.jsonl"
            rows = [json.loads(s) for s in sched.read_text().splitlines()]
            rows[0]["admissions"] = [ej("a", 68)]
            rows[1]["admissions"] = []
            sched.write_text("".join(json.dumps(row) + "\n" for row in rows))
            r = analyze_session(folder)
            self.assertIn("admission", r)
            info = r["admission"]
            self.assertEqual(info["lag_ns"], {"a": 58})
            first = info["first_batch"]
            self.assertEqual(first["admission_gate_shift_ns"], 58)
            self.assertEqual(first["post_admission_wait_ns"], 32)
            self.assertEqual(
                first["signed_cost_error_ns"],
                r0["diagnosis"]["batches"][0]["signed_cost_error_ns"],
            )
            self.assertEqual(
                first["issue_end_drift_ns"], first["signed_cost_error_ns"] - 58 - 32
            )
            self.assertEqual(
                first["admitted_end_drift_ns"], first["signed_cost_error_ns"] - 32
            )
            self.assertIsNone(info["issue_replay_first_divergence"])
            self.assertIsNone(info["admitted_replay_first_divergence"])


class ClockTest(unittest.TestCase):
    def setUp(self):
        from uni3sim_pro import admission, qwen4_cli

        self.assertTrue(
            hasattr(admission, "clock_diff"), "missing observed-clock policy replay"
        )
        self.run_clock = admission.clock_diff
        src = workload(qwen4_cli)
        src["requests"].append(
            {**src["requests"][0], "id": "b", "at_ns": 20, "output_ids": [1]}
        )
        self.requests = src["requests"]

        def member(i, n):
            return {"id": i, "before": n, "scheduled": 1}

        self.batches = [
            {
                "members": ms,
                "schedule_begin_ns": 100 + i * 100,
                "update_end_ns": 140 + i * 100,
            }
            for i, ms in enumerate(
                ([member("a", 0)], [member("a", 1)], [member("b", 0)])
            )
        ]
        src["steps"] = [{"members": r["members"]} for r in self.batches]
        self.src = src

    def test_using_observed_clock_eliminates_timing_driven_divergence(self):
        from uni3sim_pro import admission, qwen4_cli

        oracle = admission.simulate_admitted(
            qwen4_cli, self.src, 8, {"a": 40, "b": 230}
        )
        self.assertEqual(oracle["first_shape_difference"]["index"], 1)
        self.assertIsNone(
            self.run_clock(self.requests, {"a": 50, "b": 250}, self.batches, 0, 16, 4)
        )

    def test_same_clock_and_admissions_reveal_policy_mismatch(self):
        r = self.run_clock(self.requests, {"a": 50, "b": 200}, self.batches, 0, 16, 4)
        self.assertEqual(r["index"], 1)
        self.assertEqual(r["fixed"], [["a", 1, 1]])
        self.assertEqual(r["free"], [["a", 1, 1], ["b", 0, 1]])
        self.assertEqual(r["observed_start_ns"], 200)
        self.assertIsNone(
            self.run_clock(self.requests, {"a": 50, "b": 170}, self.batches, 0, 16, 1)
        )
