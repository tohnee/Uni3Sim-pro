"""CPU transport fixture for the opt-in TP8 rank observers.

Eight processes exercise the production recorder on a synthetic device clock and fake
communication backend. IPC models the observation plumbing, not real collectives.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

from uni3sim_pro.rank_launch import RankSchedulerMixin


def profile_fixture(rec, rank):
    from contextlib import nullcontext

    class Chrome:
        def start(self):
            pass

        def stop(self):
            pass

        def export_chrome_trace(self, path):
            events = []

            def mark(cat, name, t, d, **args):
                events.append(
                    {
                        "cat": cat,
                        "name": name,
                        "ts": t,
                        "dur": d,
                        "args": args,
                        "ph": "X",
                        "pid": 100,
                        "tid": 1,
                    }
                )

            for i, e in enumerate(rec.rows):
                kind = e["kind"]
                mark("user_annotation", "uni3.rank." + kind + ".L0", i, 0.8)
                mark("cuda_runtime", "cudaLaunchKernel", i + 0.1, 0.1, correlation=i)
                mark(
                    "kernel",
                    "fixture_" + kind,
                    100 + e["start_ns"] / 1000,
                    (e["end_ns"] - e["start_ns"]) / 2000,
                    stream=e["stream_id"],
                    device=rank,
                    correlation=i,
                )
            Path(path).write_text(
                json.dumps({"source_kind": "cpu_fixture", "traceEvents": events})
            )

    return Chrome, nullcontext


def run(rank, disabled=False):
    from tests.test_rank_capture import FakeCuda, group_fixture, tensor
    from uni3sim_pro.rank_capture import Recorder

    family = os.environ["UNI3SIM_RANK_FAMILY"]
    key = f"UNI3SIM_{family.upper()}_"
    sid = os.environ[key + "SESSION_ID"]
    dest = Path(os.environ[key + "JOURNAL"]).with_name(f"rank-{rank}.jsonl")
    cuda = FakeCuda()
    group, dist = group_fixture(cuda)
    comm = group.device_communicator
    rec = Recorder(
        cuda,
        session_id=sid,
        family=family,
        rank=rank,
        world_size=8,
        device_uuid=f"CPU-FAKE-{rank}",
        source_kind="cpu_fixture",
    )
    rec.install_group(group, dist)
    batches = os.getenv("UNI3SIM_RANK_PROFILE_BATCHES")
    if batches:
        rec.configure_profiler(
            map(int, batches.split(",")), dest.parent, *profile_fixture(rec, rank)
        )
    if family == "qwen4":
        from tests.qwen4_observe_fixture import make_observations
    with dest.open("x", buffering=1) as sink:
        print("ready", flush=True)
        for line in sys.stdin:
            rows = json.loads(line)
            n = sum(m["scheduled"] for m in rows)
            rec.begin(rows)
            comm.ca_comm.ok = n == 1 and not disabled
            comm.all_reduce(tensor(n * (5120 if family == "ds41" else 2048)))
            with cuda.stream(2):
                cuda.wait_stream(1)
                with rec.span("prefetch", backend="cpu_fixture_host_table"):
                    cuda.advance(300 + rank * 3)
            with rec.span("compute", backend="cpu_fixture_layer", layer=0):
                cuda.advance(240 + n * 30)
            cuda.wait_stream(2)
            comm.all_gather(tensor(n * 64), -1)
            result = rec.finish(runner_members=rows)
            result["worker_pid"] = os.getpid()
            if family == "qwen4":
                result["observations"] = make_observations(rows)
            sink.write(json.dumps(result, separators=(",", ":")) + "\n")
            print("ok", flush=True)


class _Scheduler:
    def admit(self, rid):
        self._enqueue_waiting_request(NS(request_id=rid))

    def _enqueue_waiting_request(self, request):
        self.requests[request.request_id] = request

    def schedule(self, batch):
        return batch

    def update_from_output(self, batch, payload):
        return payload


class Fixture(RankSchedulerMixin, _Scheduler):
    _rank_source = "synthetic_scheduler"
    vllm_config = NS(parallel_config=NS(tensor_parallel_size=8))

    def __init__(self, model, family, disable_custom=False):
        self.model = model
        self.requests = {}
        self.journal_env = f"UNI3SIM_{family.upper()}_JOURNAL"
        self.pool = []
        for rank in range(8):
            worker = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "tests.rank_loopback_workers",
                    str(rank),
                    str(int(disable_custom)),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
            self.pool.append(worker)
        for worker in self.pool:
            if worker.stdout.readline().strip() != "ready":
                raise RuntimeError("synthetic worker initialization failed")

    def step(self, rid, before, scheduled):
        row = {"id": rid, "before": before, "scheduled": scheduled}
        out = NS(
            scheduled_cached_reqs=NS(req_ids=[rid], num_computed_tokens=[before]),
            scheduled_new_reqs=[],
            num_scheduled_tokens={rid: scheduled},
            scheduled_spec_decode_tokens={},
            preempted_req_ids=set(),
        )
        self.schedule(out)
        for worker in self.pool:
            worker.stdin.write(json.dumps([row]) + "\n")
            worker.stdin.flush()
        for worker in self.pool:
            if worker.stdout.readline().strip() != "ok":
                raise RuntimeError("synthetic worker terminated during capture")
        self.update_from_output(out, None)


if __name__ == "__main__":
    run(int(sys.argv[1]), len(sys.argv) > 2 and sys.argv[2] == "1")
