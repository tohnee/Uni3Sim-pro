"""V1 scheduler IDs and worker-local observation of eager TP communicator dispatch."""

from functools import wraps
from time import monotonic_ns

from .tp2_merge import batch_key
from .vllm_observation import members


def allocator_geometry(config):
    groups = []
    for group in config.kv_cache_groups:
        spec = group.kv_cache_spec
        groups.append(
            dict(
                layers=len(group.layer_names),
                block_tokens=spec.block_size,
                kv_heads=spec.num_kv_heads,
                head_dim=spec.head_size,
                dtype=str(spec.dtype).removeprefix("torch."),
                layer_page_bytes=spec.page_size_bytes,
            )
        )
    return dict(
        num_blocks=config.num_blocks,
        reserved_bytes=sum(t.size for t in config.kv_cache_tensors),
        groups=groups,
    )


class SchedulerJournal:
    def __init__(self, run_id, emit, *, drain_on_marker_decode=False):
        self.prefix = "cmpl-" + run_id + "-"
        self.marker = "cmpl-uni3seal-" + run_id + "-0"
        self.emit = emit
        self.next_id = 0
        self.open = None
        self.sealed = False
        self.drain_on_marker_decode = drain_on_marker_decode

    def begin(self, output, start):
        keys = set(output.num_scheduled_tokens)
        selected = {k for k in keys if k.startswith(self.prefix)}
        output.uni3sim_step_id = None
        output.uni3sim_seal = self.marker in keys
        if output.uni3sim_seal and self.drain_on_marker_decode:
            output.uni3sim_seal = any(m["id"]==self.marker and m["before"]>=2 for m in members(output))
        if self.open is not None or (selected and (keys != selected or self.sealed)):
            raise ValueError("overlapping steps, foreign cohort or capture already sealed")
        if selected:
            output.uni3sim_step_id = self.next_id
            self.next_id += 1
            self.open = dict(
                kind="step", id=output.uni3sim_step_id, start_ns=start, members=members(output)
            )

    def finish(self, output, results, now):
        items = [item for group in results.values() for item in group.outputs]
        if output.uni3sim_step_id is not None:
            row = self.open
            if row is None or output.uni3sim_step_id != row["id"]:
                raise ValueError("scheduler result identity mismatch")
            tokens = {i.request_id: list(i.new_token_ids) for i in items if i.new_token_ids}
            for m in row["members"]:
                m["ids"] = tokens.pop(m["id"], [])
            if tokens:
                raise ValueError("outputs for unscheduled request")
            row["release_ns"] = now
            self.emit(row)
            self.open = None
        if not self.sealed and any(
            i.request_id == self.marker and i.finish_reason is not None for i in items
        ):
            self.emit(dict(kind="sealed"))
            self.sealed = True


class RankTimer:
    def __init__(self, cuda, emit):
        self.cuda, self.emit = cuda, emit
        self.anchor = self.mark()
        self.anchor.synchronize()  # once, during warmup on this rank
        self.active = None
        self.inner = None
        self.pending = []
        self.sealed = False
        self.dma = None

    def mark(self):
        event = self.cuda.Event(enable_timing=True)
        event.record(self.cuda.current_stream())
        return event

    def install(self, comm, dist):
        def inner_hook(obj, name, path, uses_dist=False, void_result=False):
            if obj is None:
                return
            original = getattr(obj, name)

            @wraps(original)
            def traced(*args, **kwargs):
                row = self.inner
                if row is None or (uses_dist and kwargs.get("group") is not comm.device_group):
                    return original(*args, **kwargs)
                start = self.mark()
                result = original(*args, **kwargs)
                if row["core_pair"] is None and (uses_dist or void_result or result is not None):
                    row.update(path=path, core_pair=(start, self.mark()))
                return result

            setattr(obj, name, traced)

        for owner, method, path in (
            (comm.ca_comm, "custom_all_reduce", "custom"),
            (comm.qr_comm, "quick_all_reduce", "quick_reduce"),
            (comm.symm_mem_comm, "all_reduce", "symm_mem"),
            (comm.pynccl_comm, "all_reduce", "pynccl"),
        ):
            inner_hook(owner, method, path)
        inner_hook(getattr(comm.pynccl_comm, "nccl", None), "ncclAllReduce", "pynccl", void_result=True)
        for method in ("all_reduce", "all_gather_into_tensor", "gather"):
            inner_hook(dist, method, "torch_nccl", uses_dist=True)

        def wrap(kind):
            original = getattr(comm, kind)

            @wraps(original)
            def traced(input_, *args, **kwargs):
                if self.active is None:
                    return original(input_, *args, **kwargs)
                row = dict(
                    kind=kind,
                    dtype=str(input_.dtype).removeprefix("torch."),
                    input_shape=list(input_.shape),
                    input_contiguous=input_.is_contiguous(),
                    dim=None,
                    input_bytes=input_.numel() * input_.element_size(),
                    path="unresolved",
                    core_pair=None,
                )
                if kind == "gather":
                    row["dst"] = kwargs.get("dst", args[0] if args else 0)
                if kind != "all_reduce":
                    pos = 1 if kind == "gather" else 0
                    dim = kwargs.get("dim", args[pos] if len(args) > pos else -1)
                    row["dim"] = dim if dim >= 0 else dim + len(input_.shape)
                self.inner = row
                begin = self.mark()
                try:
                    result = original(input_, *args, **kwargs)
                    row["outer_pair"] = begin, self.mark()
                finally:
                    self.inner = None
                row["output_bytes"] = 0 if result is None else result.numel() * result.element_size()
                row["output_shape"] = None if result is None else list(result.shape)
                self.active.append(row)
                return result

            setattr(comm, kind, traced)

        for kind in ("all_reduce", "all_gather", "gather"):
            wrap(kind)

    def run(self, output, original):
        if self.dma is not None:
            self.dma.active = {"id":output.uni3sim_step_id}
        if output.uni3sim_seal and not self.sealed:
            # A connector can submit an older request's store on the marker call itself.
            if self.dma is not None:
                result = original(output)
                self.dma.drain(wait=True)
            self.drain(wait=True)
            self.emit(dict(kind="sealed"))
            self.sealed = True
            if self.dma is not None:
                return result
        if output.uni3sim_step_id is None:
            result=original(output)
            if self.dma is not None and not self.sealed:
                self.dma.drain(wait=False)
            return result
        batch = batch_key(members(output))
        host_start = monotonic_ns()
        start = self.mark()
        ops = []
        self.active = ops
        try:
            result = original(output)
            end = self.mark()
        finally:
            self.active = None
        row = dict(
            kind="step",
            id=output.uni3sim_step_id,
            batch=batch,
            runner_start_ns=host_start,
            runner_end_ns=monotonic_ns(),
            ops=ops,
        )
        self.pending.append((row, start, end))
        if self.dma is not None:
            self.dma.drain(wait=False)
        self.drain(wait=False)
        return result

    def drain(self, wait):
        def ns(first, last):
            return round(first.elapsed_time(last) * 1e6)

        pending = []
        for row, start, end in self.pending:
            if wait:
                end.synchronize()
            elif not end.query():
                pending.append((row, start, end))
                continue
            row.update(
                gpu_start_ns=ns(self.anchor, start), gpu_end_ns=ns(self.anchor, end), gpu_ns=ns(start, end)
            )
            for op in row["ops"]:
                outer = op.pop("outer_pair")
                core = op.pop("core_pair")
                op["begin_ns"], op["end_ns"] = (ns(start, x) for x in outer)
                op["core_begin_ns"], op["core_end_ns"] = (
                    (ns(start, x) for x in core) if core else (None, None)
                )
            self.emit(row)
        self.pending = pending
