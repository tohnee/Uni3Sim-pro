"""Single-node text calibration job contracts without GPU dependencies."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tests.test_unified_offline import H20, H100, launch, read


class RankLaunch(unittest.TestCase):
    def test_journal_and_worker_are_only_on_the_observed_server(self):
        for family in ("ds41", "qwen4"):
            for sku in (H20, H100):
                with (
                    tempfile.TemporaryDirectory() as tmp,
                    self.subTest(model=family, sku=sku),
                ):
                    dest = Path(tmp) / "out"
                    p = launch(
                        family,
                        sku,
                        8,
                        dest,
                        "--dry-run",
                        "--rank-capture",
                        "--control-first",
                        UNI3SIM_RANK_CAPTURE="1",
                        UNI3SIM_PHASECAL="1",
                    )
                    self.assertEqual(0, p.returncode, p.stderr)
                    cfg = read(dest / "launch.json")
                    self.assertEqual(cfg["session_order"], ["control", "observed"])
                    for mode in ("control", "observed"):
                        obs = mode == "observed"
                        contract = cfg[mode]
                        self.assertEqual(obs, contract["rank_capture"])
                        cmd = contract["serve_argv"]
                        self.assertIn("--language-model-only", cmd)
                        self.assertNotIn("--speculative-config", cmd)
                        self.assertEqual(obs, "--worker-cls" in cmd)
                        self.assertEqual(obs, "--scheduler-cls" in cmd)
                        if obs:
                            self.assertEqual(
                                cmd[cmd.index("--worker-cls") + 1],
                                "uni3sim_pro.rank_worker.RankWorker",
                            )
                            self.assertTrue(
                                cmd[cmd.index("--scheduler-cls") + 1].startswith(
                                    "uni3sim_pro.rank_scheduler."
                                )
                            )

    def test_rejects_incompatible_tp(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = launch(
                "qwen4", H20, 4, Path(tmp) / "out", "--dry-run", "--rank-capture"
            )
            self.assertNotEqual(0, p.returncode)
            self.assertIn("TP8", p.stderr)

    def test_existing_unobserved_service_does_not_inherit_rank_hooks(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "out"
            p = launch("ds41", H20, 8, dest, "--dry-run", UNI3SIM_RANK_CAPTURE="1")
            self.assertEqual(p.returncode, 0, p.stderr)
            for mode in ("control", "observed"):
                self.assertFalse(read(dest / "launch.json")[mode]["rank_capture"])


def scheduler_output(names=("alpha", "beta")):
    cached = SimpleNamespace(
        req_ids=list(names), num_computed_tokens=list(range(len(names)))
    )
    return SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=cached,
        num_scheduled_tokens={k: i + 1 for i, k in enumerate(names)},
        scheduled_spec_decode_tokens={},
        preempted_req_ids=set(),
    )


class Native:
    vllm_config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=8)
    )
    model = SimpleNamespace(MODEL="fixture", REVISION="rev")
    journal_env = "UNI3SIM_DS41_JOURNAL"

    def schedule(self, out):
        return out

    def update_from_output(self, sched, runner):
        return runner


class SchedulerTiming(unittest.TestCase):
    def setUp(self):
        from uni3sim_pro.rank_launch import RankSchedulerMixin

        self.s = type("Scheduler", (RankSchedulerMixin, Native), {})()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        out = Path(tmp.name)
        env = patch.dict(
            os.environ,
            UNI3SIM_DS41_SESSION_ID="session",
            UNI3SIM_DS41_JOURNAL=str(out / "scheduler.jsonl"),
        )
        env.start()
        self.addCleanup(env.stop)
        self.log = out / "scheduler-batches.jsonl"

    def test_empty_and_ordinary_batches_keep_returned_values_and_host_times(self):
        import json

        from uni3sim_pro.phasecal_clock import clock_domain

        for names in ((), ("a", "b"), (), ("c",)):
            sched = scheduler_output(names)
            self.assertIs(sched, self.s.schedule(sched))
            payload = object()
            self.assertIs(payload, self.s.update_from_output(sched, payload))
        rows = [json.loads(v) for v in self.log.read_text().splitlines()]
        self.assertEqual([v["batch_index"] for v in rows], [0, 1])
        times = [
            v[k]
            for v in rows
            for k in (
                "schedule_begin_ns",
                "schedule_ns",
                "update_begin_ns",
                "update_end_ns",
            )
        ]
        self.assertEqual(sorted(times), times)
        self.assertEqual(
            rows[0]["members"][1], {"id": "b", "before": 1, "scheduled": 2}
        )
        self.assertEqual(rows[0]["clock_domain"], clock_domain("session"))
        self.assertEqual(rows[0]["source_kind"], "native_scheduler")
        self.assertEqual(rows[0]["model"], "fixture")

    def test_mismatched_updates_and_overlapping_schedules_refused(self):
        obj = scheduler_output()
        self.s.schedule(obj)
        with self.assertRaises(ValueError):
            self.s.update_from_output(scheduler_output(), None)
        with self.assertRaises(ValueError):
            self.s.schedule(obj)
        self.assertFalse(self.log.exists())


class ContextPlans(unittest.TestCase):
    def test_shape_plan_crosses_sparse_budget_in_both_models(self):
        from tests.test_unified_offline import ROOT
        from uni3sim_pro import ds41_model, qwen4_model
        from uni3sim_pro.glm_capture import tokenize_plan

        plan = read(ROOT / "config/rank-boundary-plan.json")
        self.assertGreater(len(plan["requests"][0]["prompt_ids"]), 2052)
        self.assertGreater(len({r["at_ns"] for r in plan["requests"]}), 1)
        self.assertEqual(
            tokenize_plan(plan, 0, 4096, model=ds41_model),
            tokenize_plan(plan, 0, 4096, model=qwen4_model),
        )
        with self.assertRaises(ValueError):
            tokenize_plan(plan, 0, 2048, model=qwen4_model)


class Loopback(unittest.TestCase):
    def test_eight_worker_observation_yields_independent_client_and_reusable_analysis(
        self,
    ):
        import json
        import subprocess
        import sys

        from tests.test_unified_offline import ROOT

        for family in ("ds41", "qwen4"):
            with tempfile.TemporaryDirectory() as tmp, self.subTest(family=family):
                work = Path(tmp) / family
                task = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.rank_loopback",
                        family,
                        str(work),
                        "--control-first",
                        "--warmup",
                        "--portable",
                    ],
                    cwd=ROOT,
                    text=True,
                    check=False,
                    capture_output=True,
                    timeout=90,
                    env=dict(
                        os.environ,
                        UNI3SIM_RANK_CAPTURE="1",
                        UNI3SIM_RANK_FAMILY="wrong",
                        UNI3SIM_PHASECAL="1",
                    ),
                )
                if task.returncode:
                    for log in work.glob("*/server.log"):
                        print(log.read_text())
                self.assertEqual(task.returncode, 0, task.stderr)
                obs, control = work / "observed", work / "control"
                report = read(work / "rank-analysis.json")
                admissions = report["admission"]["requests"]
                self.assertEqual(
                    {r["id"] for r in admissions},
                    {r["id"] for r in read(obs / "trace.json")["requests"]},
                )
                for row in admissions:
                    self.assertGreaterEqual(row["lag_ns"], 0)
                    self.assertGreaterEqual(row["queue_ns"], 0)
                self.assertFalse(
                    read(work / "comparison.json")["hardware_run_performed"]
                )
                self.assertTrue(read(obs / "session.json")["rank_capture"])
                self.assertFalse(read(control / "session.json")["rank_capture"])
                self.assertEqual(len(list(control.glob("*.jsonl"))), 0)
                timing = [
                    json.loads(line)
                    for line in (obs / "scheduler-batches.jsonl")
                    .read_text()
                    .splitlines()
                ]
                client = read(obs / "client.json")
                self.assertTrue(timing)
                self.assertGreater(
                    read(work / "rank-analysis.json")["excluded_untracked_batches"], 0
                )
                self.assertEqual(
                    read(obs / "client.json")["clock_domain"], "cpu-loopback-host"
                )
                self.assertNotIn(str(ROOT), (work / "launch.json").read_text())
                self.assertEqual(timing[0]["clock_domain"], client["clock_domain"])
                pids = set()
                for rank in range(8):
                    rows = [
                        json.loads(line)
                        for line in (obs / f"rank-{rank}.jsonl")
                        .read_text()
                        .splitlines()
                    ]
                    pids.add(rows[0]["worker_pid"])
                    self.assertEqual(rows[0]["rank"], rank)
                    self.assertEqual(rows[0]["session_id"], client["session_id"])
                    self.assertEqual(rows[0]["source_kind"], "cpu_fixture")
                    self.assertEqual(len(rows), len(timing))
                    self.assertTrue(rows[0]["events"])
                    if family == "qwen4":
                        self.assertEqual(rows[0]["observations"]["status"], "complete")
                self.assertEqual(len(pids), 8)
                from uni3sim_pro.rank_analysis import analyze_session

                self.assertEqual(
                    read(work / "rank-analysis.json"),
                    json.loads(json.dumps(analyze_session(work))),
                )


class ControlledDispatch(unittest.TestCase):
    def test_custom_disabled_in_both_sessions_with_same_warmup(self):
        for family in ("ds41", "qwen4"):
            with tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp) / "out"
                proc = launch(
                    family,
                    H20,
                    8,
                    dest,
                    "--dry-run",
                    "--rank-capture",
                    "--disable-custom-all-reduce",
                    "--warmup",
                )
                self.assertEqual(0, proc.returncode, proc.stderr)
                cfg = read(dest / "launch.json")
                self.assertTrue(cfg["warmup"])
                for mode in ("observed", "control"):
                    self.assertIn(
                        "--disable-custom-all-reduce", cfg[mode]["serve_argv"]
                    )

    def test_warmup_and_measurement_have_disjoint_engine_ids(self):
        import sys
        from shlex import quote

        from scripts.glm_session import session
        from tests.test_unified_offline import ROOT

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "control"
            wrapper = Path(tmp) / "python"
            wrapper.write_text(
                "#!/bin/bash\nset -eu\nshift 2\nexec "
                + quote(sys.executable)
                + ' -m tests.glm_loopback_server --family ds41 "$@"\n'
            )
            wrapper.chmod(0o755)
            args = SimpleNamespace(
                plan=ROOT / "config/rank-smoke-plan.json",
                target=H100,
                family="ds41",
                mode="control",
                rank_capture=True,
                dspark_k=0,
                port=0,
                engram_placement="host",
                out=out,
                warmup=True,
                tp=8,
                budget=16,
                max_len=2048,
                cap=4,
                startup_timeout=30,
            )
            with patch.dict(os.environ, DS41_PYTHON=str(wrapper)):
                session(args)
            first, second = read(out / "warmup-client.json"), read(out / "client.json")
            self.assertLess(
                first["client_trace"]["window_end_ns"],
                second["client_trace"]["window_start_ns"],
            )
            self.assertEqual(len(first["engine_ids"]), len(second["engine_ids"]))
            self.assertTrue(
                set(first["engine_ids"].values()).isdisjoint(
                    second["engine_ids"].values()
                )
            )
