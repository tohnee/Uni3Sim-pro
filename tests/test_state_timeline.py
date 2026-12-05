import importlib.util
import unittest

from uni3sim_pro.fabric import Operation

RATES = {
    "compute_tflops": 1,
    "hbm_gbytes_s": 1,
    "host_gbytes_s": 1,
    "link_gbytes_s": 1,
    "step_launch_ns": 2,
}


class StateTimelineTest(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(
            importlib.util.find_spec("uni3sim_pro.state_timeline"),
            "missing state and dependency timeline",
        )
        from uni3sim_pro.state_timeline import StateTimeline

        self.engine = StateTimeline(2, RATES)

    def test_join_waits_for_host_and_gpu_then_charges_one_gather(self):
        g = self.engine.new_step()
        read = g.add("fetch", "host", host_bytes=10)
        proj = g.add("projection", "gpu", flops=16000, hbm_bytes=12)
        message = Operation("all_gather", "ring", (0, 1), 4)
        gather = g.add("gather", "fabric", operation=message, after=[read, proj])
        result = g.finish()
        by_id = {e["id"]: e for e in result["events"]}
        self.assertEqual(by_id[proj]["end_ns"], 10)
        self.assertEqual(by_id[gather]["start_ns"], 12)
        self.assertEqual(result["duration_ns"], 16)
        self.assertEqual(
            result["totals"],
            {"flops": 16000, "hbm_bytes": 12, "host_bytes": 10, "logical_tx_bytes": 8},
        )
        self.assertEqual(result["critical_path"], [read, gather])

    def test_two_ready_fetches_queue_on_shared_host_bus(self):
        g = self.engine.new_step()
        first = g.add("rank0", "host", host_bytes=8)
        last = g.add("rank1", "host", host_bytes=9)
        result = g.finish()
        self.assertEqual(result["duration_ns"], 19)
        self.assertEqual(result["critical_path"], [first, last])
        self.assertEqual(result["events"][1]["queue_ns"], 8)

    def test_invalid_resource_charge_and_unknown_predecessor(self):
        g = self.engine.new_step()
        for kwargs in (
            {"resource": "fabric"},
            {"resource": "host", "flops": 1},
            {"resource": "gpu", "host_bytes": 2},
            {"resource": "gpu", "flops": -1},
            {"resource": "gpu", "after": ["not here"]},
            {
                "resource": "fabric",
                "operation": Operation("all_reduce", "ring", (0, 2), 8),
            },
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                g.add("bad", **kwargs)

    def test_versions_span_batches_and_reclamation_is_per_request(self):
        a = ("alice", "kv", 2, 0, 4)
        b = ("bob", "kv", 2, 0, 4)
        graph = self.engine.new_step()
        producer = graph.add("owner", "gpu", writes=[a, b], flops=10)
        graph.finish()
        g = self.engine.new_step()
        g.add("consumer", "gpu", reads=[a], flops=5)
        event = g.finish()["events"][0]
        self.assertIn(producer, event["after"])
        self.assertEqual(event["reads"], [list(a)])
        g = self.engine.new_step()
        g.add("publish", "gpu", reads=[b])
        report = g.finish(release=["alice"])
        self.assertEqual(report["live_state_keys"], 1)
        g = self.engine.new_step()
        with self.assertRaises(ValueError):
            g.add("discarded", "gpu", reads=[a])
        g.add("still-live", "gpu", reads=[b])

    def test_writer_waits_for_all_readers_of_previous_version(self):
        old = ("r", "rows", 2, -1, 10)
        new = (*old[:-1], 12)
        g = self.engine.new_step()
        g.add("owner", "gpu", flops=2000, writes=[old])
        read = g.add("slow-reader", "host", host_bytes=100, reads=[old])
        g.add("overwrite", "gpu", flops=2000, reads=[old], writes=[new])
        row = g.finish()["events"][-1]
        self.assertEqual(row["start_ns"], 103)
        self.assertIn(read, row["after"])

    def test_invalid_state_reference_does_not_mutate_prior_version(self):
        a = ("a", "index", 2, 0, 1)
        g = self.engine.new_step()
        g.add("producer", "gpu", writes=[a])
        for i, bad in enumerate(
            [
                ("b", "index", 2, 0, 1),
                ("a", "index", 4, 0, 1),
                ("a", "index", 2, 1, 1),
                (*a[:-1], 0),
                (*a[:-1], 2),
            ]
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                g.add(str(i), "gpu", reads=[bad])
        for i, writes in enumerate(
            [
                [a],
                [(*a[:-1], 0)],
                [(*a[:-1], 2), a],
                [("a", "kv", 1, 2, 1)],
                [("a", "kv", 1, 0, True)],
            ]
        ):
            with self.subTest(writes=writes), self.assertRaises(ValueError):
                g.add(str(i), "gpu", writes=writes)
        g.add("read-initial", "gpu", reads=[a])
        self.assertEqual(g.finish()["live_state_keys"], 1)

    def test_abandoned_graph_never_publishes_or_overwrites_committed_state(self):
        a = ("a", "index", 2, 0, 1)
        g = self.engine.new_step()
        g.add("uncommitted", "gpu", writes=[a])
        other = self.engine.new_step()
        with self.assertRaises(ValueError):
            other.add("bad", "gpu", reads=[a])
        other.add("empty", "gpu")
        other.finish()
        with self.assertRaises(ValueError):
            g.finish()

    def test_cost_mismatch_cannot_commit_new_version(self):
        g = self.engine.new_step()
        a = ("a", "kv", 0, 0, 1)
        g.add("produce", "gpu", writes=[a], hbm_bytes=1)
        expected = {"flops": 0, "hbm_bytes": 2, "host_bytes": 0, "logical_tx_bytes": 0}
        with self.assertRaisesRegex(ValueError, "conservation"):
            g.finish(expected=expected)
        with self.assertRaises(ValueError):
            self.engine.new_step().add("absent", "gpu", reads=[a])


class SchedulingTest(unittest.TestCase):
    def run_case(self, ns, **opts):
        from inspect import signature

        from uni3sim_pro.ds41_cli import check_input, smoke_input
        from uni3sim_pro.text_replay import BatchCosts, simulate_text

        self.assertIn(
            "graph_for",
            signature(BatchCosts).parameters,
            "batch cost cannot be supplied by a state graph",
        )
        data = smoke_input()
        # The third request can join only after enough virtual time has passed.
        data["requests"][2]["at_ns"] = 50

        def work(members):
            return {
                "flops_by_op": {},
                "bytes_by_op": {"ngram_host": ns, "tp_collective": 12},
            }

        def populate(g, members, work):
            previous, current = [], []
            for m in members:
                state = (m["id"], "ctx", 1, -1)
                if m["before"]:
                    previous.append((*state, m["before"]))
                current.append((*state, m["before"] + m["scheduled"]))
            fetch = g.add(
                "fetch", "host", reads=previous, writes=current, host_bytes=ns
            )
            g.add(
                "publish",
                "fabric",
                operation=Operation("all_gather", "ring", (0, 1, 2, 3), 1),
                after=[fetch],
            )

        def make(data, requests, world, rates, limit):
            return BatchCosts(
                requests,
                world,
                rates,
                limit,
                work,
                lambda lengths, tp: {"total": sum(lengths)},
                graph_for=populate,
            )

        return simulate_text(
            data,
            4,
            check_input=check_input,
            make_costs=make,
            default_rates=RATES,
            duration_formula="aggregate",
            **opts,
        )

    def test_cost_drives_both_clocks_and_changes_free_membership(self):
        fast, slow = self.run_case(1), self.run_case(60)
        self.assertEqual(fast["workload_sha256"], slow["workload_sha256"])
        for mode in ("fixed", "free"):
            for step in slow[mode]["steps"]:
                graph = step["resource_timeline"]
                self.assertEqual(graph["duration_ns"], 65)
                self.assertEqual(graph["origin_ns"] + 65, step["end_ns"])
            self.assertEqual(
                slow[mode]["steps"][-1]["resource_timeline"]["live_state_keys"], 0
            )

        def batch2(result, mode):
            return [m["id"] for m in result[mode]["steps"][1]["members"]]

        self.assertNotIn("later", batch2(fast, "free"))
        self.assertIn("later", batch2(slow, "free"))
        self.assertEqual(batch2(fast, "fixed"), batch2(slow, "fixed"))
        self.assertEqual(slow["timing_source"], "uncalibrated_resource_timeline")

    def test_message_backend_replaces_only_that_event_price(self):
        from inspect import signature

        from uni3sim_pro.text_replay import simulate_text

        self.assertIn("message_model", signature(simulate_text).parameters)
        spec = {
            "backend": "baseline",
            "design": {"lane_gbps": 8, "lanes": 1, "link_ns": 1},
        }
        r = self.run_case(1, message_model=spec)
        t = r["free"]["steps"][0]["resource_timeline"]
        # 15us startup + three link delays + 12 bytes across four senders at 1 GB/s.
        self.assertEqual(t["busy_ns"]["fabric"], 15006)
        self.assertEqual(t["duration_ns"], 15009)
        self.assertEqual(r["assumptions"]["messages"]["backend"], "baseline")

    def test_summary_accounts_for_critical_work_once_per_batch(self):
        r = self.run_case(60)
        for mode in ("fixed", "free"):
            branch = r[mode]
            n = len(branch["steps"])
            self.assertIn("resource_summary", branch)
            summary = branch["resource_summary"]
            self.assertEqual(
                summary["busy_ns"], {"gpu": 0, "host": 60 * n, "fabric": 3 * n}
            )
            self.assertEqual(
                summary["critical_ns"],
                {"gpu": 0, "host": 60 * n, "fabric": 3 * n, "launch": 2 * n},
            )
            self.assertEqual(summary["messages"], {"all_gather": n})
            self.assertEqual(summary["totals"]["logical_tx_bytes"], 12 * n)
            self.assertEqual(summary["priced_ns"], n * 65)
