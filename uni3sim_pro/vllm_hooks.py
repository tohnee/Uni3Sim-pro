"""Observe vLLM 0.11 V1 without changing its scheduling decisions or synchronizing hot steps."""

from functools import wraps
from hashlib import sha256
import json
from time import monotonic_ns
from .calibration import ROOT, VERSION
from .vllm_observation import members, swap_payload


def verify_sources(package_root, version):
    lock = json.loads((ROOT / "config/vllm-source-lock.json").read_text())
    if version != VERSION:
        raise ValueError("unsupported vLLM source version: " + version)
    for name, digest in lock["python_files"].items():
        if sha256((package_root / name).read_bytes()).hexdigest() != digest:
            raise ValueError("vLLM source differs from pinned release: " + name)


class ObservedScheduler:
    def schedule(self):
        start = monotonic_ns()
        output = super().schedule()
        self.recorder.begin(output, start)
        return output

    def update_from_output(self, scheduler_output, model_runner_output):
        results = super().update_from_output(scheduler_output, model_runner_output)
        self.recorder.finish(scheduler_output, results)
        marker = "cmpl-uni3seal-" + self.run_id + "-0"
        if not self.sealed and any(
            item.request_id == marker and item.finish_reason is not None
            for group in results.values()
            for item in group.outputs
        ):
            self.recorder.drain(wait=True)
            self.write_event(dict(kind="sealed", run_id=self.run_id))
            self.sealed = True
        return results


class Recorder:
    def __init__(self, cuda, emit, *, observe_attention=False, anchor=None):
        self.cuda = cuda
        self.emit = emit
        self.observe_attention = observe_attention
        self.anchor = anchor
        if self.anchor is None:
            self.anchor = self.mark(cuda.current_stream())
            self.anchor.synchronize()
        self.pending = []
        self.active = None
        self.next_id = 0

    def mark(self, stream):
        event = self.cuda.Event(enable_timing=True)
        event.record(stream)
        return event

    def begin(self, output, start):
        if self.active is not None:
            raise ValueError("only single-flight depth-one capture is supported")
        self.active = dict(output=output, id=self.next_id, start_ns=start, members=members(output))
        self.next_id += 1

    def finish(self, output, results):
        s = self.active
        if s is None or s.pop("output") is not output:
            raise ValueError("scheduler and runner step identities differ")
        self.active = None
        release = monotonic_ns()
        if s["members"]:
            if "device_pair" not in s:
                raise ValueError("GPU runner hook missing in scheduler process; require uni executor")
            outputs = {
                x.request_id: list(x.new_token_ids)
                for group in results.values()
                for x in group.outputs
                if x.new_token_ids
            }
            for m in s["members"]:
                m["ids"] = outputs.pop(m["id"], [])
            if outputs:
                raise ValueError("scheduler emitted tokens for an unscheduled request")
            pair = s.pop("device_pair")
            self.pending.append(("step", dict(s, release_ns=release), pair))
        self.drain(wait=False)

    def drain(self, wait):
        remaining = []
        for kind, data, (start, end) in self.pending:
            if wait:
                end.synchronize()
            elif not end.query():
                remaining.append((kind, data, (start, end)))
                continue
            data.update(
                gpu_start_ns=round(self.anchor.elapsed_time(start) * 1e6),
                gpu_end_ns=round(self.anchor.elapsed_time(end) * 1e6),
                gpu_ns=round(start.elapsed_time(end) * 1e6),
            )
            self.emit({"kind": kind, kind: data})
        self.pending = remaining


def install_worker_hooks(recorder, runner_cls, connector_cls, handler_cls, ops):
    original = runner_cls.execute_model

    @wraps(original)
    def run(runner, scheduler_output, *args, **kwargs):
        s = recorder.active
        if s is None or s["output"] is not scheduler_output:
            raise ValueError("uncorrelated vLLM GPU execute_model")
        if not s["members"]:
            return original(runner, scheduler_output, *args, **kwargs)
        if recorder.observe_attention:
            backends = sorted(
                {group.backend.get_name() for groups in runner.attn_groups for group in groups}
            )
            recorder.emit(dict(kind="attention", backends=backends))
            recorder.observe_attention = False
        s["runner_start_ns"] = monotonic_ns()
        stream = recorder.cuda.current_stream()
        start = recorder.mark(stream)
        value = original(runner, scheduler_output, *args, **kwargs)
        s["device_pair"] = (start, recorder.mark(stream))
        s["runner_end_ns"] = monotonic_ns()
        return value

    runner_cls.execute_model = run
    install_copy_hooks(recorder,connector_cls,handler_cls,ops)


def install_copy_hooks(recorder, connector_cls, handler_cls, ops, keep_request=None):
    # The three submit callbacks run synchronously in one worker process.
    # The actual DMA continues asynchronously on its own CUDA stream.
    owner = None
    current = None

    def with_owner(fn):
        @wraps(fn)
        def wrapped(connector, *args, **kwargs):
            nonlocal owner
            if owner is not None:
                raise ValueError("nested offload submissions")
            owner = connector
            try:
                return fn(connector, *args, **kwargs)
            finally:
                owner = None

        return wrapped

    connector_cls.start_load_kv = with_owner(connector_cls.start_load_kv)
    connector_cls.start_store_kv = with_owner(connector_cls.start_store_kv)

    transfer = handler_cls.transfer_async

    @wraps(transfer)
    def submit(handler, job_id, spec):
        nonlocal current
        if owner is None or current is not None:
            raise ValueError("KV job cannot be attributed")
        req, store = owner._jobs[job_id]
        if keep_request is not None and not keep_request(req):
            return transfer(handler, job_id, spec)
        if recorder.active is None:
            raise ValueError("KV job has no submitting worker call")
        direction = "D2H" if store else "H2D"
        stream = handler.d2h_stream if store else handler.h2d_stream
        entry = dict(request_id=req, job=job_id, step=recorder.active["id"], direction=direction, bytes=0)
        current = dict(entry=entry, stream=stream)
        try:
            accepted = transfer(handler, job_id, spec)
            if not accepted or "start" not in current:
                raise ValueError("empty or failed native KV copy")
            recorder.pending.append(("copy", entry, (current["start"], recorder.mark(stream))))
            return accepted
        finally:
            current = None

    handler_cls.transfer_async = submit

    native_swap = ops.swap_blocks

    @wraps(native_swap)
    def swap(src, dst, block_mapping):
        if current is not None:
            direction, size = swap_payload(src, dst, block_mapping)
            if direction != current["entry"]["direction"]:
                raise ValueError("native KV copy direction mismatch")
            current["entry"]["bytes"] += size
            if "start" not in current:
                current["start"] = recorder.mark(current["stream"])
        return native_swap(src, dst, block_mapping)

    ops.swap_blocks = swap
