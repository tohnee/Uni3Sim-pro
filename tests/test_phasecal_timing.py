"""CPU exercise of the synchronous 0.34 Worker and Scheduler method boundaries."""

import json
import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from tests.test_ds41_cluster import args
from uni3sim_pro.ds41_probe import plan


def schedule():
    return NS(
        num_scheduled_tokens={"req": 3},
        total_num_scheduled_tokens=3,
        scheduled_new_reqs=[],
        scheduled_cached_reqs=NS(
            req_ids=["req"], num_computed_tokens=[10], resumed_req_ids=[]
        ),
        scheduled_spec_decode_tokens={"req": [11, 12]},
        preempted_req_ids=[],
    )


class FakeEvent:
    counter = 0

    def __init__(self, enable_timing):
        assert enable_timing

    def record(self, stream):
        type(self).counter += 1
        self.n = self.counter
        self.stream = stream

    def synchronize(self):
        self.done = True

    def elapsed_time(self, end):
        assert end.done and self.stream is end.stream
        return (end.n - self.n) * 0.125


class TimingTests(unittest.TestCase):
    def test_scheduler_bounds_exclude_old_observer_snapshot_and_json_writes(self):
        from uni3sim_pro import phasecal_timing as timing

        self.assertTrue(
            hasattr(timing, "NativeUpdateBoundary"),
            "time the native update inside the observer",
        )

        class Engine:
            def update_from_output(self, s, o):
                self.calls.append("native")

        class Base(timing.NativeUpdateBoundary, Engine):
            pass

        class Observer:
            def update_from_output(self, s, o):
                self.calls.append("snapshot")
                super().update_from_output(s, o)
                self.calls.append("write")

        class Measured(Observer, Base):
            pass

        obj = Measured()
        obj.calls = []
        with patch.object(
            timing,
            "monotonic_ns",
            side_effect=lambda: obj.calls.append("clock") or len(obj.calls),
        ):
            obj.update_from_output(None, None)
        self.assertEqual(obj.calls, ["snapshot", "clock", "native", "clock", "write"])
        self.assertEqual(obj._phase_inner_bounds, (2, 4))

    def test_observer_only_adds_worker_and_scheduler_for_opt_in(self):
        for k, scheduler in ((0, "TimedTargetScheduler"), (5, "TimedDSparkScheduler")):
            a = args("h100-sxm-80gb", 8)
            a.dspark_k = k
            with patch.dict(
                os.environ, {"UNI3SIM_PHASECAL": "1", "UNI3SIM_DS41_JOURNAL": "j"}
            ):
                cmd = plan(a)["serve_argv"]
                self.assertIn("--worker-cls", cmd)
                self.assertEqual(
                    cmd[cmd.index("--scheduler-cls") + 1].split(".")[-1], scheduler
                )
            with patch.dict(
                os.environ, {"UNI3SIM_PHASECAL": "1", "UNI3SIM_DS41_JOURNAL": ""}
            ):
                cmd = plan(a)["serve_argv"]
                self.assertNotIn("--worker-cls", cmd)
                self.assertNotIn("--scheduler-cls", cmd)

    def test_two_workers_write_scoped_events_without_substituting_host_elapsed(self):
        self.assertIsNotNone(
            find_spec("uni3sim_pro.phasecal_timing"), "missing tagged CUDA recorder"
        )
        from uni3sim_pro.phasecal_timing import WorkerTimingMixin

        class Base:
            def execute_model(self, s):
                return 42

            def sample_tokens(self, grammar):
                self.model_runner.sample(11)
                if self.model_runner.speculator:
                    self.model_runner.speculator.propose()
                return "sampled"

        class Worker(WorkerTimingMixin, Base):
            def _phase_cuda(self):
                return NS(
                    Event=FakeEvent,
                    current_stream=lambda device: self,
                    get_device_properties=lambda device: NS(uuid=f"GPU-{self.rank}"),
                )

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                {
                    "UNI3SIM_DS41_JOURNAL": tmp + "/j",
                    "UNI3SIM_DS41_SESSION_ID": "session",
                },
            ),
        ):
            for rank, use_spec in ((0, True), (1, False)):
                worker = Worker()
                worker.rank = rank
                worker.device = rank
                worker.vllm_config = NS(parallel_config=NS(tensor_parallel_size=2))
                runner = NS(
                    sample=lambda x: x,
                    speculator=NS(propose=lambda: 1) if use_spec else None,
                )
                worker.model_runner = runner
                old = runner.sample
                self.assertEqual(worker.execute_model(schedule()), 42)
                self.assertEqual(worker.sample_tokens(None), "sampled")
                self.assertIs(runner.sample, old)
                row = json.loads((Path(tmp) / f"phases-rank-{rank}.jsonl").read_text())
                self.assertEqual(
                    (row["rank"], row["device_uuid"], row["batch"]),
                    (rank, f"GPU-{rank}", 1),
                )
                self.assertEqual(
                    row["members"], [{"id": "req", "before": 10, "scheduled": 3}]
                )
                self.assertEqual(
                    (row["target_ns"], row["verify_ns"], row["draft_ns"]),
                    (125000, 125000, 125000 if use_spec else 0),
                )
                self.assertGreaterEqual(
                    row["device_complete_observed_ns"],
                    max(end for _, end in row["phase_host_bounds"].values()),
                )

    def test_scheduler_snapshots_raw_ids_and_native_logical_rollback_around_mutation(
        self,
    ):
        self.assertIsNotNone(
            find_spec("uni3sim_pro.phasecal_timing"), "missing update_from_output timer"
        )
        from uni3sim_pro.phasecal_timing import (
            NativeUpdateBoundary,
            SchedulerTimingMixin,
        )

        class Base:
            def schedule(self, throttle_prefills=False):
                return schedule()

            def update_from_output(self, s, out):
                r = self.requests.pop("req")
                r.output_token_ids.extend([11])
                r.num_computed_tokens = 11
                out.sampled_token_ids[0].pop()
                return 7

        class Scheduler(SchedulerTimingMixin, NativeUpdateBoundary, Base):
            pass

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                {
                    "UNI3SIM_DS41_JOURNAL": tmp + "/j",
                    "UNI3SIM_DS41_SESSION_ID": "session",
                },
            ),
        ):
            sched = Scheduler()
            sched.vllm_config = NS(parallel_config=NS(tensor_parallel_size=8))
            sched.requests = {"req": NS(output_token_ids=[9], num_computed_tokens=13)}
            s = sched.schedule()
            self.assertEqual(
                sched.update_from_output(
                    s, NS(req_ids=["req"], sampled_token_ids=[[11, 13]])
                ),
                7,
            )
            row = json.loads((Path(tmp) / "phases-scheduler.jsonl").read_text())
            self.assertLessEqual(row["schedule_ns"], row["update_begin_ns"])
            self.assertLessEqual(row["update_begin_ns"], row["update_end_ns"])
            m = row["members"][0]
            self.assertEqual(
                (
                    m["before"],
                    m["scheduled"],
                    m["proposed_ids"],
                    m["raw_sampled_ids"],
                    m["committed_ids"],
                    m["kv_after"],
                ),
                (10, 3, [11, 12], [11, 13], [11], 11),
            )
