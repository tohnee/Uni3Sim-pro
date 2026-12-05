"""Launch contracts and host-side synchronous scheduler spans for TP8 diagnostics."""

import json
import os
from pathlib import Path
from time import monotonic_ns

from .glm_capture import members
from .phasecal_clock import clock_domain
from .tp8_queue import QUEUES, snapshot

SCHEDULERS = {
    "ds41": "uni3sim_pro.rank_scheduler.DS41RankScheduler",
    "qwen4": "uni3sim_pro.rank_scheduler.Qwen4RankScheduler",
}
WORKER = "uni3sim_pro.rank_worker.RankWorker"


def configure_hooks(argv, family, tp):
    """Called by both the dry run and real service subprocess."""
    worker = os.getenv("UNI3SIM_RANK_CAPTURE") == "1"
    light = os.getenv("UNI3SIM_LIGHT_CAPTURE") == "1"
    if worker and light:
        raise ValueError("ambiguous collection mode")
    if not worker and not light:
        return False
    if (
        tp != 8
        or os.getenv("UNI3SIM_RANK_FAMILY") != family
        or "--scheduler-cls" not in argv
        or "--worker-cls" in argv
        or "--speculative-config" in argv
        or not json.loads(argv[argv.index("--engram-config") + 1])["cpu_offload"]
    ):
        raise ValueError(
            "rank capture requires observed host-table TP8 without speculation"
        )
    argv[argv.index("--scheduler-cls") + 1] = SCHEDULERS[family]
    if worker:
        argv.extend(["--worker-cls", WORKER])
    return worker


def rank_env(env, enabled, family, light=False):
    env.pop("UNI3SIM_LIGHT_CAPTURE", None)
    if light and enabled:
        raise ValueError("ambiguous collection mode")
    env.pop("UNI3SIM_RANK_CAPTURE", None)
    env.pop("UNI3SIM_RANK_FAMILY", None)
    if light:
        env.update(UNI3SIM_LIGHT_CAPTURE="1", UNI3SIM_RANK_FAMILY=family)
    if enabled:
        env.update(UNI3SIM_RANK_CAPTURE="1", UNI3SIM_RANK_FAMILY=family)


class RankSchedulerMixin:
    """One completed record per nonempty schedule, including untargeted warmup."""

    _rank_source = "native_scheduler"
    _rank_pending = None
    _rank_index = 0

    def _enqueue_waiting_request(self, request):
        # Both pinned schedulers enqueue a new request before publishing it in
        # self.requests. Resuming an existing request does not reset admission.
        if request.request_id in self.requests:
            return super()._enqueue_waiting_request(request)
        begin = monotonic_ns()
        result = super()._enqueue_waiting_request(request)
        admitted = monotonic_ns()
        self.__dict__.setdefault("_rank_admissions", []).append(
            {
                "id": request.request_id,
                "enqueue_begin_ns": begin,
                "admitted_ns": admitted,
            }
        )
        return result

    def schedule(self, *args, **kwargs):
        begin = monotonic_ns()
        queue = snapshot(self)
        if queue is not None:
            queue.update(
                throttle_prefills=bool(
                    kwargs.get(
                        "throttle_prefills",
                        args[0] if args and type(args[0]) is bool else False,
                    )
                ),
                snapshot_end_ns=monotonic_ns(),
            )
        output = super().schedule(*args, **kwargs)
        stamp = monotonic_ns()
        if output.num_scheduled_tokens:
            if self._rank_pending is not None:
                raise ValueError(
                    "overlapping schedules exceed synchronous rank contract"
                )
            if queue is not None:
                queue["after_counts"] = {k: len(getattr(self, k)) for k in QUEUES}
                used = sum(output.num_scheduled_tokens.values())
                queue.update(
                    used=used,
                    scheduled_left=queue["scheduled_limit"] - used,
                    input_left=queue["input_limit"] - used,
                )
            self._rank_pending = (
                queue,
                output,
                members(output),
                begin,
                stamp,
                self.__dict__.pop("_rank_admissions", []),
            )
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        if not scheduler_output.num_scheduled_tokens:
            return super().update_from_output(scheduler_output, model_runner_output)
        if self._rank_pending is None or self._rank_pending[1] is not scheduler_output:
            raise ValueError("batch identity mismatch on scheduler update")
        queue, _, batch, begin, stamp, admissions = self._rank_pending
        update_begin = monotonic_ns()
        result = super().update_from_output(scheduler_output, model_runner_output)
        update_end = monotonic_ns()
        sid = os.environ[self.journal_env.replace("_JOURNAL", "_SESSION_ID")]
        record = {
            "source_kind": self._rank_source,
            "model": self.model.MODEL,
            "revision": self.model.REVISION,
            "session_id": sid,
            "clock_domain": clock_domain(sid),
            "world_size": self.vllm_config.parallel_config.tensor_parallel_size,
            "batch_index": self._rank_index,
            "members": batch,
            "admissions": admissions,
            **({"decision_queue": queue} if queue is not None else {}),
            "schedule_begin_ns": begin,
            "schedule_ns": stamp,
            "update_begin_ns": update_begin,
            "update_end_ns": update_end,
        }
        out = Path(os.environ[self.journal_env]).with_name("scheduler-batches.jsonl")
        with out.open("x" if self._rank_index == 0 else "a") as f:
            f.write(json.dumps(record, separators=(",", ":")) + "\n")
        self._rank_pending = None
        self._rank_index += 1
        return result
