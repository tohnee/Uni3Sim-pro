"""Native synchronous engine/worker adapters, also exercised on CPU contract doubles."""

import json
import os
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from time import monotonic_ns

from .dspark_observer import capture_before, finish_batch
from .phasecal_clock import clock_domain


def _members(s):
    cached = s.scheduled_cached_reqs
    positions = dict(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
    positions.update((r.req_id, r.num_computed_tokens) for r in s.scheduled_new_reqs)
    return [
        {"id": key, "before": positions[key], "scheduled": num}
        for key, num in s.num_scheduled_tokens.items()
    ]


class _PhaseSink:
    _phase_seq = 0

    def _write_phase(self, file, source, **data):
        self._phase_seq += 1
        sid = os.environ["UNI3SIM_DS41_SESSION_ID"]
        out = Path(os.environ["UNI3SIM_DS41_JOURNAL"]).parent / file
        row = dict(
            session_id=sid,
            batch=self._phase_seq,
            world_size=self.vllm_config.parallel_config.tensor_parallel_size,
            clock_domain=clock_domain(sid),
            source_kind=source,
            **data,
        )
        # One writer per file. First record requires an unused session path.
        with out.open("x" if self._phase_seq == 1 else "a", encoding="utf-8") as f:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")


class NativeUpdateBoundary:
    """Wrap the vLLM parent update after existing observers have saved their snapshots."""

    def update_from_output(self, scheduler_output, model_runner_output):
        begin = monotonic_ns()
        result = super().update_from_output(scheduler_output, model_runner_output)
        self._phase_inner_bounds = (begin, monotonic_ns())
        return result


class SchedulerTimingMixin(_PhaseSink):
    def schedule(self, *args, **kwargs):
        output = super().schedule(*args, **kwargs)
        if output.num_scheduled_tokens:
            if getattr(self, "_scheduled_batch", None) is not None:
                raise RuntimeError(
                    "multiple in-flight schedules exceed the synchronous phase contract"
                )
            self._scheduled_batch = (output, monotonic_ns())
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        if not scheduler_output.num_scheduled_tokens:
            return super().update_from_output(scheduler_output, model_runner_output)
        scheduled, stamp = self._scheduled_batch
        if scheduled is not scheduler_output:
            raise RuntimeError("scheduler round identity differs during output update")
        # Retain the request objects while it is still possible to see unclipped
        # verifier output; vLLM mutates the sample array at stop and retires requests.
        proposed = {
            k: list(ids)
            for k, ids in scheduler_output.scheduled_spec_decode_tokens.items()
        }
        saved = capture_before(
            scheduler_output, model_runner_output, self.requests, proposed
        )
        result = super().update_from_output(scheduler_output, model_runner_output)
        start, stop = self._phase_inner_bounds
        self._write_phase(
            "phases-scheduler.jsonl",
            "native_scheduler",
            schedule_ns=stamp,
            update_begin_ns=start,
            update_end_ns=stop,
            members=finish_batch(saved)["members"],
        )
        self._scheduled_batch = None
        return result


class WorkerTimingMixin(_PhaseSink):
    _phase_active = False

    def _phase_cuda(self):
        from torch import cuda

        return cuda

    @contextmanager
    def _measure_phase(self, name):
        if name in self._phase_events:
            raise RuntimeError(f"{name} ran twice in a synchronous worker batch")
        a, b = (self._phase_cuda().Event(enable_timing=True) for _ in range(2))
        stream = self._phase_cuda().current_stream(self.device)
        begin = monotonic_ns()
        a.record(stream)
        yield
        b.record(stream)
        self._phase_bounds[name] = [begin, monotonic_ns()]
        self._phase_events[name] = (a, b)

    @contextmanager
    def _intercept(self, obj, method, stage):
        # Restore the original descriptor lookup or original instance attribute.
        original = getattr(obj, method)
        had_override = method in vars(obj)

        @wraps(original)
        def measured(*args, **kwargs):
            with self._measure_phase(stage):
                return original(*args, **kwargs)

        setattr(obj, method, measured)
        try:
            yield
        finally:
            if had_override:
                setattr(obj, method, original)
            else:
                delattr(obj, method)

    def execute_model(self, scheduler_output):
        if not scheduler_output.num_scheduled_tokens:
            return super().execute_model(scheduler_output)
        if self._phase_active:
            raise RuntimeError(
                "worker forward started before previous sample completed"
            )
        self._phase_members = _members(scheduler_output)
        self._phase_events = {}
        self._phase_bounds = {}
        self._phase_active = True
        with self._measure_phase("target"):
            return super().execute_model(scheduler_output)

    def sample_tokens(self, grammar_output):
        if not self._phase_active:
            return super().sample_tokens(grammar_output)
        # 0.34 V2: sample includes LM head and rejection sampling. propose is
        # a separate call later in sample_tokens; time only these inner calls.
        with ExitStack() as hooks:
            hooks.enter_context(self._intercept(self.model_runner, "sample", "verify"))
            if self.model_runner.speculator is not None:
                hooks.enter_context(
                    self._intercept(self.model_runner.speculator, "propose", "draft")
                )
            result = super().sample_tokens(grammar_output)
        if "verify" not in self._phase_events:
            raise RuntimeError("missing verification call in nonempty text batch")
        durations = {"draft_ns": 0}
        for stage, (a, b) in self._phase_events.items():
            b.synchronize()
            durations[stage + "_ns"] = round(a.elapsed_time(b) * 1_000_000)
        observed = monotonic_ns()
        device_uuid = str(self._phase_cuda().get_device_properties(self.device).uuid)
        self._write_phase(
            f"phases-rank-{self.rank}.jsonl",
            "cuda_events",
            rank=self.rank,
            device_uuid=device_uuid,
            members=self._phase_members,
            device_complete_observed_ns=observed,
            phase_host_bounds=self._phase_bounds,
            **durations,
        )
        self._phase_active = False
        return result
