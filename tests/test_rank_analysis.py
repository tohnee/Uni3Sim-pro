import unittest
from copy import deepcopy


def member(key, before=0, n=1):
    return {"id": key, "before": before, "scheduled": n}


def fixture():
    meta = {"session_id": "run", "model": "test", "revision": "v1", "world_size": 8}
    ids = {"a": "wire-a", "b": "wire-b"}
    batches = []
    ranks = {r: [] for r in range(8)}
    for i, members in enumerate(
        [
            [member("warmup")],
            [member("wire-a-0", 0, 2), member("wire-b")],
            [member("wire-a-0", 2)],
        ]
    ):
        row = dict(**meta, members=members, batch_index=i)
        batches.append(
            dict(
                **row,
                clock_domain="host",
                source_kind="synthetic_scheduler",
                schedule_begin_ns=i * 100,
                schedule_ns=i * 100 + 2,
                update_begin_ns=i * 100 + 90,
                update_end_ns=i * 100 + 94,
            )
        )
        for r, journal in ranks.items():
            journal.append(
                dict(
                    **{**row, "members": deepcopy(members[::-1])},
                    rank=r,
                    device_uuid=f"gpu{r}",
                    clock_domain=f"gpu{r}",
                    source_kind="cpu_fixture",
                    events=[],
                    duration_ns=75,
                )
            )
    return batches, ranks, meta, ids, "host", False


class MergeTest(unittest.TestCase):
    def test_warmup_is_excluded_and_worker_order_preserved(self):
        from uni3sim_pro.rank_analysis import merge

        batches, workers = merge(*fixture())
        self.assertEqual([b["batch_index"] for b in batches], [1, 2])
        self.assertEqual([r["rank"] for r in workers[1]], list(range(8)))
        self.assertEqual(workers[0][2]["members"], [member("b"), member("a", 0, 2)])
        self.assertEqual(batches[0]["members"], [member("a", 0, 2), member("b")])

    def test_rejects_missing_duplicate_or_misattributed_ranks_and_stale_steps(self):
        from uni3sim_pro.rank_analysis import merge

        for key, value in (
            ("session_id", "else"),
            ("rank", 7),
            ("world_size", 4),
            ("device_uuid", "gpu7"),
            ("source_kind", "cuda_events"),
            ("model", "other"),
            ("batch_index", 2),
            ("members", [member("wire-a-0", 1), member("wire-b")]),
        ):
            args = fixture()
            args[1][0][1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                merge(*args)
        args = fixture()
        args[1][1].pop()
        with self.assertRaises(ValueError):
            merge(*args)
        del args[1][1]
        with self.assertRaises(ValueError):
            merge(*args)

    def test_rejects_overlapping_scheduler_windows_clock_mismatch_and_mixed_requests(
        self,
    ):
        from uni3sim_pro.rank_analysis import merge

        for k, v in (
            ("clock_domain", "other"),
            ("schedule_begin_ns", 92),
            ("update_end_ns", 105),
            ("source_kind", "native_scheduler"),
        ):
            args = fixture()
            args[0][1][k] = v
            with self.assertRaises(ValueError):
                merge(*args)
        args = fixture()
        del args[3]["b"]
        with self.assertRaises(ValueError):
            merge(*args)


def event(kind, start, end, stream=1, **kw):
    return dict(
        kind=kind,
        start_ns=start,
        end_ns=end,
        stream_id=stream,
        clock_domain="gpu0",
        **kw,
    )


def comm(start=6, end=8, name="all_reduce", size=4096):
    return event(
        name, start, end, payload_bytes=size, backend="pynccl", ranks=list(range(8))
    )


def rank(*events):
    return {
        "rank": 0,
        "device_uuid": "gpu0",
        "clock_domain": "gpu0",
        "duration_ns": 100,
        "events": list(events),
    }


class TimeTest(unittest.TestCase):
    def test_union_overlap_excludes_comm_and_ignores_duplicate_compute_windows(self):
        from uni3sim_pro.rank_analysis import rank_windows

        r = rank_windows(
            rank(
                event("compute", 2, 12),
                event("compute", 3, 9),
                comm(),
                event("prefetch", 4, 10, 2),
                event("prefetch", 8, 18, 2),
            )
        )
        self.assertEqual(r["prefetch_ns"], 14)
        self.assertEqual(r["compute_scope_ns"], 10)
        self.assertEqual(r["scope_overlap_ns"], 8)
        self.assertEqual(r["distinct_stream_overlap_excluding_comm_ns"], 6)
        self.assertEqual(r["prefetch_outside_compute_scope_ns"], 6)

    def test_same_stream_nesting_is_not_concurrent_and_absence_is_unknown(self):
        from uni3sim_pro.rank_analysis import rank_windows

        a = event("prefetch", 0, 15)
        self.assertEqual(
            rank_windows(rank(a, event("compute", 5, 10)))[
                "distinct_stream_overlap_excluding_comm_ns"
            ],
            0,
        )
        self.assertIsNone(rank_windows(rank(a))["scope_overlap_ns"])
        self.assertIsNone(
            rank_windows(rank(event("compute", 5, 10)))[
                "prefetch_outside_compute_scope_ns"
            ]
        )

    def test_refuses_cross_clock_and_out_of_bounds_intervals(self):
        from uni3sim_pro.rank_analysis import rank_windows

        for bad in (
            {"start_ns": 9},
            {"end_ns": 101},
            {"clock_domain": "host"},
            {"start_ns": -1},
        ):
            with self.assertRaises(ValueError):
                rank_windows(rank({**comm(), **bad}))


def predicted(*messages):
    return [
        {
            "name": "e" + str(i),
            "operation": {k: m[k] for k in ("kind", "payload_bytes", "ranks")},
            "start_ns": 0,
            "end_ns": 3,
        }
        for i, m in enumerate(messages)
    ]


class MessageTest(unittest.TestCase):
    def test_group_counts_once_and_retains_input_bytes_for_gather(self):
        from uni3sim_pro.rank_analysis import compare_messages

        m = comm()
        g = comm(10, 15, "all_gather", 65536)
        ranks = [dict(rank(m, dict(g, end_ns=15 + r)), rank=r) for r in range(8)]
        c = compare_messages(ranks, predicted(m, g), 65536)
        self.assertEqual(c["group_calls"], 2)
        self.assertEqual(c["small_group_calls"], 2)
        self.assertEqual(c["ordinal_pairs"][1]["slowest_rank_ns"], 12)
        self.assertEqual(c["ordinal_pairs"][1]["predicted_minus_slowest_ns"], -9)
        self.assertEqual(c["ordinal_pairs"][1]["input_bytes"], 65536)
        self.assertEqual(c["ordinal_pairs"][1]["backend_by_rank"], ["pynccl"] * 8)

    def test_rank_or_reference_mismatch_disables_ordinal_timing_pairing(self):
        from uni3sim_pro.rank_analysis import compare_messages

        m = comm()
        g = comm(name="gather")
        rows = [dict(rank(m, g), rank=r) for r in range(8)]
        c = compare_messages(rows, predicted(m, comm(name="all_gather")), 1024)
        self.assertEqual(c["first_reference_mismatch"]["index"], 1)
        self.assertEqual(c["ordinal_pairs"], [])
        self.assertEqual(c["small_group_calls"], 0)
        rows[-1] = dict(rank(m), rank=7)
        c = compare_messages(rows, predicted(m, g), 65536)
        self.assertEqual(c["first_rank_mismatch"]["rank"], 7)
        self.assertIsNone(c["group_calls"])
        self.assertEqual(c["ordinal_pairs"], [])


def step(members, start, cost):
    return {
        "members": members,
        "start_ns": start,
        "end_ns": start + cost,
        "cost_ns": cost,
        "resource_timeline": {"events": [], "duration_ns": cost},
    }


def inputs():
    from uni3sim_pro.rank_analysis import merge

    batches, ranks = merge(*fixture())
    fixed = [step(batches[0]["members"], 0, 60), step(batches[1]["members"], 60, 80)]
    free = deepcopy(fixed)
    free[1]["members"] = [member("b", 1)]
    return batches, ranks, fixed, free, {"a": 0, "b": 0, "later": 90}, 100, 65536


class DiagnosisTest(unittest.TestCase):
    def test_error_separates_batch_durations_from_accumulated_clock_drift(self):
        from uni3sim_pro.rank_analysis import diagnose

        r = diagnose(*inputs())
        b = r["batches"][1]
        self.assertEqual(b["observed_start_ns"], 100)
        self.assertEqual(b["observed_wall_ns"], 94)
        self.assertEqual(b["signed_cost_error_ns"], -14)
        self.assertEqual(b["start_drift_ns"], -40)
        self.assertEqual(b["end_drift_ns"], -54)
        self.assertEqual(b["previous_gap_ns"], 6)
        self.assertEqual(b["max_worker_duration_ns"], 75)
        self.assertEqual(b["predicted_minus_max_worker_ns"], 5)
        self.assertEqual(r["worst_absolute_batch_error_index"], 0)
        self.assertEqual(r["mae_ns"], 24)

    def test_first_difference_reports_prior_error_and_arrival_candidates(self):
        from uni3sim_pro.rank_analysis import diagnose

        r = diagnose(*inputs())["first_free_divergence"]
        self.assertEqual(r["index"], 1)
        self.assertEqual(r["prefix_cost_error_ns"], -34)
        self.assertEqual(r["prefix_end_drift_ns"], -34)
        self.assertEqual(r["client_issues_between_boundaries"], ["later"])
        self.assertEqual(r["observed_start_ns"], 100)
        self.assertEqual(r["free_start_ns"], 60)
        args = list(inputs())
        args[3] = args[2]
        self.assertIsNone(diagnose(*args)["first_free_divergence"])

    def test_fixed_members_must_match_measured_steps_and_arrivals(self):
        from uni3sim_pro.rank_analysis import diagnose

        args = list(inputs())
        args[2][1]["members"] = [member("b")]
        with self.assertRaises(ValueError):
            diagnose(*args)
        args = list(inputs())
        args[4]["a"] = 20
        with self.assertRaises(ValueError):
            diagnose(*args)


def disk(root):
    import json

    from uni3sim_pro import ds41_cli
    from uni3sim_pro.text_replay import digest

    def save(p, o):
        p.write_text(json.dumps(o))

    def write(p, rows):
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))

    src = ds41_cli.smoke_input()
    # One request with one prefill + one decode. Actual schedules known.
    src["requests"] = [
        {
            "id": "a",
            "prompt_ids": [11, 12, 13],
            "output_ids": [14, 15],
            "at_ns": 10,
            "scheduled_at_ns": 0,
        }
    ]
    src["steps"] = [{"members": [member("a", 0, 3)]}, {"members": [member("a", 3, 1)]}]
    plan = {"requests": [{"id": "a", "at_ns": 0, "output_tokens": 2, "text": "test"}]}
    launch = {"plan_sha256": digest(plan)}
    for mode in ("observed", "control"):
        obs = mode == "observed"
        p = root / mode
        p.mkdir()
        spec = {
            "model": src["model"],
            "revision": src["revision"],
            "world_size": 8,
            "target": "h20-sxm-141gb",
        }
        launch[mode] = dict(**spec, rank_capture=obs)
        save(
            p / "session.json",
            dict(
                **spec,
                mode=mode,
                completed=True,
                session_id=mode,
                rank_capture=obs,
                scheduler_observed=obs,
                hardware_run_performed=False,
            ),
        )
        trace = dict(
            deepcopy(src),
            session_id=mode,
            source_kind="external_schedule",
            world_size=8,
        )
        if not obs:
            trace["requests"][0]["at_ns"] = 40
        result = ds41_cli.simulate(trace, 8, resource_timeline=True)
        ct = dict(result["fixed"]["trace"], endpoint="client")
        w = {k: v for k, v in trace.items() if k not in ("world_size", "steps")}
        w["source_kind"] = "external_workload"
        cap = {
            "session_id": mode,
            "world_size": 8,
            "workload": w,
            "client_trace": ct,
            "clock_domain": "host",
            "engine_ids": {"a": "a"},
        }
        save(p / "client.json", cap)
        save(p / "plan.json", plan)
        if not obs:
            continue
        result = ds41_cli.simulate(trace, 8, resource_timeline=True, client=cap)
        save(p / "trace.json", trace)
        save(p / "replay.json", result)
        sched = []
        workers = {r: [] for r in range(8)}
        for i, step in enumerate(src["steps"]):
            t = 100 + i * 100
            row = dict(**spec, session_id=mode, batch_index=i, members=step["members"])
            sched.append(
                dict(
                    **row,
                    clock_domain="host",
                    source_kind="synthetic_scheduler",
                    schedule_begin_ns=t,
                    schedule_ns=t + 2,
                    update_begin_ns=t + 88,
                    update_end_ns=t + 90,
                )
            )
            for r, journal in workers.items():
                journal.append(
                    dict(
                        **row,
                        rank=r,
                        device_uuid=f"dev{r}",
                        clock_domain="gpu0",
                        source_kind="cpu_fixture",
                        duration_ns=80,
                        events=[comm()],
                    )
                )
        write(p / "scheduler-batches.jsonl", sched)
        for r, rows in workers.items():
            write(p / f"rank-{r}.jsonl", rows)
    save(root / "launch.json", launch)


class SessionTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        disk(self.root)

    def test_free_for_control_uses_its_actual_issues_and_no_observed_ledger(self):
        from uni3sim_pro.rank_analysis import analyze_session

        r = analyze_session(self.root)
        c = r["independent_control"]
        self.assertFalse(r["hardware_run_performed"])
        self.assertEqual(c["issue_minus_observed_ns"], {"a": 30})
        self.assertTrue(c["matched_output_ids"])
        self.assertEqual(c["free_on_control_arrivals"]["first_batch_start_ns"], 40)
        self.assertEqual(
            c["free_on_control_arrivals"]["errors"]["inferencex"]["p90_ttft_ns"][
                "signed"
            ],
            0,
        )
        self.assertEqual(r["batch_count"], 2)

    def test_control_with_sidecar_or_stale_replay_rejected(self):
        import json

        from uni3sim_pro.rank_analysis import analyze_session

        side = self.root / "control" / "rank-1.jsonl"
        side.touch()
        with self.assertRaises(ValueError):
            analyze_session(self.root)
        side.unlink()
        f = self.root / "observed" / "replay.json"
        r = json.loads(f.read_text())
        r["session_id"] = "other"
        f.write_text(json.dumps(r))
        with self.assertRaises(ValueError):
            analyze_session(self.root)

    def test_different_output_ids_are_reported_as_unpaired(self):
        import json

        from uni3sim_pro.rank_analysis import analyze_session

        f = self.root / "control" / "client.json"
        c = json.loads(f.read_text())
        c["workload"]["requests"][0]["output_ids"][0] += 1
        f.write_text(json.dumps(c))
        r = analyze_session(self.root)["independent_control"]
        self.assertFalse(r["matched_output_ids"])
        self.assertIsNone(r["paired_relative_errors"])


class SummaryTest(unittest.TestCase):
    def test_inner_backend_windows_stay_separate_from_outer(self):
        from uni3sim_pro.rank_analysis import dispatch_profile

        a = comm(2, 10)
        b = dict(a, core_start_ns=3, core_end_ns=7)
        values = dispatch_profile([[rank(a, b, dict(a, payload_bytes=65537))]], 65536)
        self.assertEqual(values[0]["size_class"], "small")
        self.assertEqual(values[0]["outer_ns"]["samples"], 2)
        self.assertEqual(values[0]["core_ns"]["samples"], 1)
        self.assertEqual(values[0]["outside_core_ns"]["median"], 4)
        self.assertIsNone(values[1]["core_ns"])
        with self.assertRaises(ValueError):
            dispatch_profile([[rank(dict(b, core_start_ns=1))]], 65536)

    def test_conditional_qwen_is_separate_from_default(self):
        from tests.test_qwen4_observe import joined
        from uni3sim_pro import qwen4_cli
        from uni3sim_pro.rank_analysis import conditional

        data, rows = joined()
        p = conditional(qwen4_cli, data, rows, {"resource_timeline": True})
        self.assertEqual(p["coverage"]["status"], "complete")
        self.assertTrue(p["replay"]["routes_sha256"])
        self.assertIn("first_shape_difference", p["replay"])
        self.assertNotIn("routes", data)

    def test_empty_observation_is_not_called_measured(self):
        from tests.test_qwen4_observe import joined
        from uni3sim_pro import qwen4_cli
        from uni3sim_pro.rank_analysis import conditional

        data, rows = joined()
        rows[0][0].pop("observations")
        p = conditional(qwen4_cli, data, rows, {"resource_timeline": True})
        self.assertEqual(p["coverage"]["status"], "incomplete")
        self.assertIsNone(p["replay"])

    def test_cli_reanalysis_creates_new_report_only(self):
        import json
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            disk(root)
            out = root / "new.json"
            cmd = [
                sys.executable,
                "-m",
                "uni3sim_pro.rank_analysis",
                str(root),
                "--out",
                str(out),
            ]
            subprocess.run(cmd, check=True)
            obj = json.loads(out.read_text())
            self.assertEqual(obj["dispatch_profile"][0]["outer_ns"]["samples"], 16)
            self.assertIsNone(obj["qwen_observations"])
            self.assertNotEqual(
                subprocess.run(cmd, capture_output=True, check=False).returncode, 0
            )


class PhysicalPairTest(unittest.TestCase):
    def test_same_devices_and_flags_modulo_port_and_observers(self):
        from uni3sim_pro.rank_analysis import physical_pair

        devices = [{"rank": i, "uuid": f"u{i}"} for i in range(8)]
        nodes = [{"rank": i, "device_uuid": f"u{i}"} for i in range(8)]
        a = {
            "rank_capture": True,
            "serve_argv": [
                "vllm",
                "--port",
                "1",
                "--worker-cls",
                "A",
                "--scheduler-cls",
                "B",
            ],
            "hardware": {"devices": devices, "driver": "driver"},
            "vllm_version": "v1",
        }
        b = {**a, "serve_argv": ["vllm", "--port", "2"], "rank_capture": False}
        physical_pair(a, b, nodes)
        for field, val in [
            ("hardware", {"devices": devices[::-1]}),
            ("serve_argv", ["vllm", "--disable-custom-all-reduce"]),
            ("vllm_version", "v2"),
            ("rank_capture", True),
        ]:
            with self.assertRaises(ValueError):
                physical_pair(a, {**b, field: val}, nodes)
        with self.assertRaises(ValueError):
            physical_pair(a, b, nodes[::-1])
