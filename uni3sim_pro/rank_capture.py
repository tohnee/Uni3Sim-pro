"""Opt-in worker-local CUDA envelopes for synchronous text batches."""

from contextlib import contextmanager

from . import ds41_model, qwen4_model


class Recorder:
    def __init__(
        self,
        cuda,
        *,
        session_id,
        family,
        rank,
        world_size,
        device_uuid,
        source_kind="cuda_events",
    ):
        if (
            not session_id
            or not device_uuid
            or source_kind not in ("cuda_events", "cpu_fixture")
            or family not in ("ds41", "qwen4")
            or world_size not in (4, 8)
            or not 0 <= rank < world_size
        ):
            raise ValueError("invalid worker identity")
        model = ds41_model if family == "ds41" else qwen4_model
        self.cuda = cuda
        self.meta = {
            "session_id": session_id,
            "model": model.MODEL,
            "revision": model.REVISION,
            "rank": rank,
            "world_size": world_size,
            "device_uuid": str(device_uuid),
            "source_kind": source_kind,
            "family": family,
            "modality": "text",
            "speculative_tokens": 0,
        }
        self.batch_index = 0
        self.start = None
        self.pool = []
        self.cursor = 0
        self.layer = None
        self.wrapped = set()
        self.groups = {}
        self.active_message = None
        self.profile_batches = set()
        self.profile = None

    def configure_profiler(self, batches, folder, factory, annotate):
        self.profile_batches = set(batches)
        self.meta["profiler_batches"] = sorted(self.profile_batches)
        self.profile_folder = folder
        self.profile_factory = factory
        self.annotate = annotate

    def mark(self):
        if self.cursor == len(self.pool):
            self.pool.append(self.cuda.Event(enable_timing=True))
        event = self.pool[self.cursor]
        self.cursor += 1
        event.record(self.cuda.current_stream())
        return event

    def begin(self, members):
        if self.start is not None or not members:
            raise ValueError("expected a nonempty synchronous batch")
        self.rows = []
        self.members = [dict(m) for m in members]
        self.domain = (
            "/".join(
                str(self.meta[k])
                for k in ("source_kind", "session_id", "device_uuid", "rank")
            )
            + "/"
            + str(self.batch_index)
        )
        self.cursor = 0
        if self.batch_index in self.profile_batches:
            self.profile = self.profile_factory()
            self.profile.start()
        self.start = self.mark()

    @contextmanager
    def span(self, kind, *, backend="unknown", layer=None, **metadata):
        if self.start is None:
            yield {}
            return
        stream = int(self.cuda.current_stream().cuda_stream)
        row = dict(
            kind=kind,
            backend=backend,
            layer=self.layer if layer is None else layer,
            stream_id=stream,
            clock_domain=self.domain,
            **metadata,
        )
        self.rows.append(row)
        row["_start"] = self.mark()
        if self.profile is None:
            yield row
        else:
            with self.annotate(f"uni3.rank.{kind}.L{row['layer']}"):
                yield row
        if int(self.cuda.current_stream().cuda_stream) != stream:
            raise ValueError("worker call returned on a different CUDA stream")
        row["_end"] = self.mark()

    def at(self, event):
        return round(self.start.elapsed_time(event) * 1_000_000)

    def finish(self, runner_members=None):
        if self.start is None:
            raise ValueError("no worker batch active")
        end = self.mark()
        end.synchronize()
        duration = self.at(end)
        for row in self.rows:
            a, b = self.at(row.pop("_start")), self.at(row.pop("_end"))
            if not 0 <= a <= b <= duration:
                raise ValueError("event outside the worker batch")
            row.update(start_ns=a, end_ns=b)
            pair = row.pop("_core", None)
            if pair:
                c, d = map(self.at, pair)
                if not a <= c <= d <= b:
                    raise ValueError("backend span outside calling stream")
                row.update(core_start_ns=c, core_end_ns=d)
        result = dict(
            self.meta,
            batch_index=self.batch_index,
            clock_domain=self.domain,
            duration_ns=duration,
            members=self.members,
            runner_members=runner_members or self.members,
            events=self.rows,
        )
        if self.profile:
            self.profile.stop()
            name = f"kernels-rank-{self.meta['rank']}-batch-{self.batch_index}.json"
            path = self.profile_folder / name
            path.touch(exist_ok=False)
            self.profile.export_chrome_trace(str(path))
            result["profiler_trace"] = name
            import hashlib

            with path.open("rb") as stream:
                result["profiler_sha256"] = hashlib.file_digest(
                    stream, "sha256"
                ).hexdigest()
            self.profile = None
        self.start = None
        self.batch_index += 1
        return result

    def _wrap(self, obj, method, callback):
        from functools import wraps

        token = (id(obj), method)
        original = getattr(obj, method, None)
        if not callable(original) or token in self.wrapped:
            return

        @wraps(original)
        def measured(*args, **kwargs):
            if self.start is None:
                return original(*args, **kwargs)
            return callback(original, args, kwargs)

        setattr(obj, method, measured)
        self.wrapped.add(token)

    def _collective(
        self,
        group,
        obj,
        method,
        kind,
        backend=None,
        *,
        offset=0,
        void=False,
        optional=False,
        dist_group_arg=None,
    ):
        def call(original, args, kwargs):
            coordinator = group
            if dist_group_arg is not None:
                pg = kwargs.get(
                    "group",
                    args[dist_group_arg] if len(args) > dist_group_arg else None,
                )
                coordinator = self.groups.get(id(pg))
                if coordinator is None:
                    return original(*args, **kwargs)
            if getattr(obj, "disabled", False):
                return original(*args, **kwargs)
            name = coordinator.unique_name

            def invoke(row):
                if backend is None:
                    return original(*args, **kwargs)
                a = self.mark()
                result = original(*args, **kwargs)
                if (void or result is not None) and row["backend"] == "unknown":
                    row.update(
                        backend=backend, backend_api=type(obj).__name__ + "." + method
                    )
                    explicit = kwargs.get("stream")
                    if backend == "pynccl":
                        pos = 3 if kind == "all_reduce" else 2
                        explicit = args[pos] if len(args) > pos else explicit
                    if (
                        int(self.cuda.current_stream().cuda_stream) == row["stream_id"]
                        and explicit is None
                        and not kwargs.get("async_op", False)
                    ):
                        row["_core"] = (a, self.mark())
                return result

            prev = self.active_message
            if prev and prev["group"] == name and prev["kind"] == kind:
                return invoke(prev)
            tensor = (
                args[offset]
                if len(args) > offset
                else next(
                    (
                        kwargs[k]
                        for k in (
                            "input_",
                            "input_tensor",
                            "in_tensor",
                            "input",
                            "tensor",
                            "inp",
                        )
                        if k in kwargs
                    ),
                    None,
                )
            )
            if tensor is None:
                raise RuntimeError(
                    f"could not identify collective payload for {method}"
                )
            dim = None
            if kind in ("all_gather", "gather", "reduce_scatter") and getattr(
                tensor, "shape", ()
            ):
                pos = 2 if kind == "gather" else 1
                dim = (
                    kwargs.get("dim", args[pos] if len(args) > pos else -1)
                    if backend is None and not method.startswith("custom")
                    else 0
                )
                dim %= len(tensor.shape)
            with self.span(
                kind,
                api=type(obj).__name__ + "." + method,
                group=name,
                ranks=list(coordinator.ranks),
                dim=dim,
                payload_bytes=_nbytes(tensor),
                input_shape=list(tensor.shape),
                dtype=str(tensor.dtype).removeprefix("torch."),
            ) as row:
                if kind == "gather":
                    row["dst"] = kwargs.get(
                        "dst", args[1] if backend is None and len(args) > 1 else 0
                    )
                self.active_message = row
                try:
                    result = invoke(row)
                finally:
                    self.active_message = prev
                output = (
                    result
                    if hasattr(result, "numel")
                    else args[0]
                    if offset and args
                    else tensor
                    if kind == "all_reduce"
                    else None
                )
                row["output_bytes"] = (
                    _nbytes(output) if hasattr(output, "numel") else None
                )
            if result is None and (optional or backend and not void):
                self.rows.remove(row)
            return result

        self._wrap(obj, method, call)

    def fingerprint(self, obj):
        import sys
        from hashlib import sha256
        from pathlib import Path

        name = type(obj).__module__
        hashes = self.meta.setdefault("engine_sources", {})
        source = getattr(sys.modules.get(name), "__file__", None)
        if name not in hashes and source and str(source).endswith(".py"):
            hashes[name] = sha256(Path(source).read_bytes()).hexdigest()

    def install_group(self, group, dist):
        comm = group.device_communicator
        if len(group.ranks) <= 1 or comm is None:
            return
        self.fingerprint(group)
        self.fingerprint(comm)
        if group.device_group is not None:
            self.groups[id(group.device_group)] = group
        for kind in ("all_reduce", "all_gather", "reduce_scatter", "gather"):
            self._collective(group, comm, kind, kind)
        for kind in ("all_gather", "reduce_scatter"):
            self._collective(group, comm, "custom_" + kind, kind, optional=True)
        entries = (
            ("ca_comm", "custom_all_reduce", "custom"),
            ("qr_comm", "quick_all_reduce", "quick_reduce"),
            ("fi_ar_comm", "all_reduce", "flashinfer"),
            ("fi_pcie_ipc_ar_comm", "all_reduce", "flashinfer_pcie_ipc"),
            ("symm_mem_comm", "all_reduce", "symm_mem"),
            ("pynccl_comm", "all_reduce", "pynccl"),
        )
        for attr, method, backend in entries:
            self._collective(
                group, getattr(comm, attr, None), method, "all_reduce", backend
            )
        for kind in ("all_gather", "reduce_scatter"):
            self._collective(
                group, getattr(comm, "ca_comm", None), "custom_" + kind, kind, "custom"
            )
            self._collective(
                group,
                getattr(comm, "pynccl_comm", None),
                kind,
                kind,
                "pynccl",
                offset=1,
                void=True,
            )
            self._collective(group, comm, "_" + kind + "_symm_mem", kind, "symm_mem")
        for method, kind, offset, g in (
            ("all_reduce", "all_reduce", 0, 2),
            ("gather", "gather", 0, 3),
            ("all_gather_into_tensor", "all_gather", 1, 2),
            ("all_gather", "all_gather", 1, 2),
            ("reduce_scatter_tensor", "reduce_scatter", 1, 3),
        ):
            self._collective(
                None,
                dist,
                method,
                kind,
                "torch_nccl",
                offset=offset,
                void=True,
                dist_group_arg=g,
            )

    def _layer(self, layer):
        def call(original, args, kwargs):
            prev = self.layer
            self.layer = layer
            try:
                return original(*args, **kwargs)
            finally:
                self.layer = prev

        return call

    def _module_span(self, module, name, layer, method, backend, kind):
        def call(original, args, kwargs):
            details = {}
            if kind == "prefetch":
                ids = (
                    args[0] if args else kwargs.get("indices", kwargs.get("input_ids"))
                )
                if hasattr(ids, "shape"):
                    details["input_shape"] = list(ids.shape)
                    if hasattr(module, "part_n_hash_cols"):
                        details["local_row_slots"] = int(
                            ids.shape[0] * module.part_n_hash_cols
                        )
                if method == "lookup":
                    details["background"] = bool(
                        kwargs.get("background", args[2] if len(args) > 2 else False)
                    )
            with self.span(
                kind,
                backend=backend,
                layer=layer,
                module=name,
                api=type(module).__name__ + "." + method,
                **details,
            ):
                return original(*args, **kwargs)

        self._wrap(module, method, call)

    def install_model(self, model):
        import re

        coverage = {
            "placement": [],
            "lookup_sites": 0,
            "compute_sites": 0,
            "lookup_apis": [],
            "fused_mhc_layers": [],
        }
        for name, module in model.named_modules():
            match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.(.*))?$", name)
            if not match:
                continue
            layer, child = int(match[1]), match[2]
            cls = type(module).__name__
            method = None
            if child is None:
                self._wrap(module, "forward", self._layer(layer))
                if getattr(module, "fuse_mhc_all_reduce", False):
                    coverage["fused_mhc_layers"].append(layer)
            if (
                "EngramEmbedding" in cls
                and getattr(module, "cpu_offload", False)
                and not getattr(module, "peer_rows", 0)
            ):
                method, backend = "lookup", "engram_host_lookup"
            if cls.startswith("Qwen4ExpPLE"):
                if "Host" in cls and callable(getattr(module, "_lookup", None)):
                    method, backend = "_lookup", "ple_host_lookup"
                elif callable(getattr(module, "stage_rows", None)):
                    method, backend = "stage_rows", "ple_host_stage"
            if method and callable(getattr(module, method, None)):
                self._module_span(module, name, layer, method, backend, "prefetch")
                self.fingerprint(module)
                weight = getattr(module, "weight", None)
                device = str(weight.device) if hasattr(weight, "device") else None
                pinned = (
                    bool(weight.is_pinned())
                    if device == "cpu" and callable(getattr(weight, "is_pinned", None))
                    else None
                )
                coverage["placement"].append(
                    {
                        "layer": layer,
                        "module": name,
                        "backend": backend,
                        "weight_device": device,
                        "weight_pinned": pinned,
                        "weight_dtype": str(weight.dtype)
                        if hasattr(weight, "dtype")
                        else None,
                        "uva_view_at_install": getattr(module, "_uva_weight", None)
                        is not None
                        or getattr(module, "_views", None) is not None,
                    }
                )
                coverage["lookup_sites"] += 1
                api = cls + "." + method
                if api not in coverage["lookup_apis"]:
                    coverage["lookup_apis"].append(api)
            elif child in ("attn", "self_attn", "linear_attn", "ffn", "mlp"):
                self._module_span(module, name, layer, "forward", child, "compute")
                coverage["compute_sites"] += 1
        if not coverage["lookup_sites"] or not coverage["compute_sites"]:
            raise ValueError(f"no supported prefetch or compute hook sites: {coverage}")
        self.meta["coverage"] = coverage


def _nbytes(t):
    return int(t.numel() * t.element_size())


def runner_order(runner, members):
    state = getattr(runner, "execute_model_state", None)
    batch = getattr(state, "input_batch", None)
    if batch is None:
        raise ValueError(
            "expected V2 GPU runner with an InputBatch in execute_model_state"
        )
    ids = list(batch.req_ids)
    lookup = {m["id"]: m for m in members}
    if len(ids) != len(members) or set(ids) != lookup.keys():
        raise ValueError("runner request IDs differ from scheduler members")
    result = [lookup[k] for k in ids]
    if [int(n) for n in batch.num_scheduled_tokens] != [m["scheduled"] for m in result]:
        raise ValueError("runner token length differs from scheduler members")
    return result


class RankWorkerMixin:
    """Monitor nonempty V2 synchronous execute_model + sample_tokens batches."""

    _rec = None

    def _rank_setup(self):
        import os
        from pathlib import Path

        import torch
        import torch.distributed as dist
        import vllm
        from vllm.distributed import parallel_state as ps

        if os.environ.get("UNI3SIM_RANK_CAPTURE") != "1":
            raise RuntimeError("rank worker requires opt-in")
        family = os.environ["UNI3SIM_RANK_FAMILY"]
        prefix = f"UNI3SIM_{family.upper()}_"
        session_id = os.environ[prefix + "SESSION_ID"]
        out = Path(os.environ[prefix + "JOURNAL"]).parent
        cfg = self.vllm_config
        tp = cfg.parallel_config.tensor_parallel_size
        if (
            cfg.speculative_config is not None
            or cfg.scheduler_config.async_scheduling
            or not cfg.model_config.enforce_eager
            or cfg.parallel_config.pipeline_parallel_size != 1
            or cfg.parallel_config.data_parallel_size != 1
            or cfg.cache_config.enable_prefix_caching
        ):
            raise ValueError(
                "rank worker requires synchronous eager TP, prefix cache and speculation off"
            )
        props = torch.cuda.get_device_properties(self.device)
        rec = Recorder(
            torch.cuda,
            session_id=session_id,
            family=family,
            rank=self.rank,
            world_size=tp,
            device_uuid=props.uuid,
        )
        rec.meta["device_index"] = getattr(self.device, "index", None)
        profiler = os.environ.get("UNI3SIM_RANK_PROFILE_BATCHES")
        if profiler:
            from torch.profiler import ProfilerActivity, profile, record_function

            batches = {int(x) for x in profiler.split(",")}
            if min(batches) < 0:
                raise ValueError("negative profiler batch")
            rec.configure_profiler(
                batches,
                out,
                lambda: profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
                ),
                record_function,
            )
            rec.meta["profiler_batches"] = sorted(batches)
        groups = [g for ref in ps._groups.values() if (g := ref()) is not None]
        if ps.get_tp_group() not in groups or not ps.get_tp_group().device_communicator:
            raise RuntimeError("missing TP communicator in group registry")
        for group in groups:
            if getattr(group, "device_communicator", None) is not None:
                rec.install_group(group, dist)
        rec.fingerprint(self.model_runner)
        model = self.model_runner.get_model()
        rec.fingerprint(model)
        rec.install_model(model)
        rec.meta.update(
            engine_version=vllm.__version__,
            torch_version=str(torch.__version__),
            cuda_version=torch.version.cuda,
            gpu_name=props.name,
            runner_class=type(self.model_runner).__module__
            + "."
            + type(self.model_runner).__name__,
        )
        obs = None
        if family == "qwen4":
            from .qwen4_observe import install_qwen

            obs = install_qwen(model)
        return rec, out / f"rank-{self.rank}.jsonl", obs

    def execute_model(self, scheduler_output):
        from .glm_capture import members

        if not scheduler_output.num_scheduled_tokens:
            return super().execute_model(scheduler_output)
        batch = members(scheduler_output)
        if self._rec is None:
            self._rec, self._rank_path, self._qwen_obs = self._rank_setup()
        if self._qwen_obs:
            self._qwen_obs.begin()
        self._rec.begin(batch)
        result = super().execute_model(scheduler_output)
        if result is not None:
            raise RuntimeError("expected V2 split execution and sampling")
        return result

    def sample_tokens(self, grammar_output):
        import json

        rec = self._rec
        if rec is None or rec.start is None:
            return super().sample_tokens(grammar_output)
        ordered = runner_order(self.model_runner, rec.members)
        result = super().sample_tokens(grammar_output)
        row = rec.finish(ordered)
        if self._qwen_obs:
            row.update(self._qwen_obs.finish(ordered))
        with self._rank_path.open(
            "x" if row["batch_index"] == 0 else "a", encoding="utf-8"
        ) as stream:
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        return result
