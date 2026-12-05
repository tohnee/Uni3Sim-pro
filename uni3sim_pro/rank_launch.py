"""Launch contracts and host-side synchronous scheduler spans for TP8 diagnostics."""

import json
import os
from pathlib import Path
from time import monotonic_ns

from .glm_capture import members
from .phasecal_clock import clock_domain

SCHEDULERS = {
    "ds41": "uni3sim_pro.rank_scheduler.DS41RankScheduler",
    "qwen4": "uni3sim_pro.rank_scheduler.Qwen4RankScheduler",
}
WORKER = "uni3sim_pro.rank_worker.RankWorker"


def configure_hooks(argv, family, tp):
    """Called by both the dry run and real service subprocess."""
    if os.getenv("UNI3SIM_RANK_CAPTURE") != "1":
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
    argv.extend(["--worker-cls", WORKER])
    return True


def rank_env(env, enabled, family):
    env.pop("UNI3SIM_RANK_CAPTURE", None)
    env.pop("UNI3SIM_RANK_FAMILY", None)
    if enabled:
        env.update(UNI3SIM_RANK_CAPTURE="1", UNI3SIM_RANK_FAMILY=family)


class RankSchedulerMixin:
    """One completed record per nonempty schedule, including untargeted warmup."""

    _rank_source = "native_scheduler"
    _rank_pending = None
    _rank_index = 0

    def schedule(self, *args, **kwargs):
        begin = monotonic_ns()
        output = super().schedule(*args, **kwargs)
        stamp = monotonic_ns()
        if output.num_scheduled_tokens:
            if self._rank_pending is not None:
                raise ValueError(
                    "overlapping schedules exceed synchronous rank contract"
                )
            self._rank_pending = (output, members(output), begin, stamp)
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        if not scheduler_output.num_scheduled_tokens:
            return super().update_from_output(scheduler_output, model_runner_output)
        if self._rank_pending is None or self._rank_pending[0] is not scheduler_output:
            raise ValueError("batch identity mismatch on scheduler update")
        _, batch, begin, stamp = self._rank_pending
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
