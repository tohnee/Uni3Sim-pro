"""Join one V1 scheduler journal and two worker journals using engine-issued IDs."""

from math import prod

from .sxm_sku import CATALOG, matches_family, verify_board

from .calibration import check_device_span, kv_summary, measured_traces
from .metrics import integer


def batch_key(members):
    return sorted((m["id"], m["before"], m["scheduled"]) for m in members)


def records(journal, identity):
    if len(journal) < 2 or journal[0]["kind"] != "meta" or journal[-1]["kind"] != "sealed":
        raise ValueError("missing journal header or final seal")
    for row in (journal[0], journal[-1]):
        if (row["run_id"], row["clock_id"]) != identity:
            raise ValueError("run ID or host boot clock mismatch")
    result = {}
    for row in journal[1:-1]:
        if row["kind"] != "step":
            raise ValueError("unexpected journal record")
        sid = integer(row["id"], "scheduler-issued step")
        if sid in result:
            raise ValueError("duplicate rank or scheduler step")
        result[sid] = row
    return result


def validate_ops(worker, rank, arm):
    end = 0
    keys = []
    for op in worker["ops"]:
        kind, dtype = op["kind"], op["dtype"]
        width = {"bfloat16": 2, "float16": 2, "float32": 4}.get(dtype)
        if (
            not width
            or not op["input_shape"]
            or any(type(n) is not int or n < 1 for n in op["input_shape"])
        ):
            raise ValueError("invalid input dtype or tensor shape")
        size = prod(op["input_shape"]) * width
        if kind not in ("all_reduce", "all_gather", "gather") or op["input_bytes"] != size:
            raise ValueError("invalid operation kind or per-rank bytes")
        if kind == "gather" and op.get("dst") not in (0, 1):
            raise ValueError("invalid gather root")
        expected = size if kind == "all_reduce" else 2 * size
        shape = list(op["input_shape"])
        dim = op["dim"]
        if type(op["input_contiguous"]) is not bool:
            raise ValueError("unknown input tensor layout")
        if kind != "all_reduce":
            if type(dim) is not int or not 0 <= dim < len(shape):
                raise ValueError("invalid gather dimension")
            shape[dim] *= 2
        elif dim is not None:
            raise ValueError("all-reduce does not change a tensor axis")
        if kind == "gather" and rank != op["dst"]:
            expected = 0
            shape = None
        if op["output_bytes"] != expected or op["output_shape"] != shape:
            raise ValueError("collective output size or root does not match semantics")
        begin, stop = (integer(op[k], k) for k in ("begin_ns", "end_ns"))
        if not end <= begin <= stop <= worker["gpu_ns"]:
            raise ValueError("unordered or overlapping collective on timing stream")
        end = stop
        cb, ce = op["core_begin_ns"], op["core_end_ns"]
        if op["path"] == "unresolved":
            if (cb, ce) != (None, None):
                raise ValueError("unresolved collective has invented inner timing")
        elif (
            op["path"] not in {"custom", "pynccl", "torch_nccl", "symm_mem", "quick_reduce"}
            or type(cb) is not int
            or type(ce) is not int
            or not begin <= cb <= ce <= stop
        ):
            raise ValueError("invalid inner dispatch or CUDA interval")
        if op["path"] == "custom" and (arm == "off" or kind != "all_reduce"):
            raise ValueError("custom dispatch inconsistent with run configuration")
        keys.append((kind, dtype, tuple(op["input_shape"]), dim, op.get("dst"), op["path"]))
    if not keys:
        raise ValueError("no TP collectives observed in a nonempty Qwen step")
    return keys


def merge(window, scheduler, workers):
    if len(workers) != 2 or not scheduler or any(not rows for rows in workers):
        raise ValueError("expected scheduler and both TP worker journals")
    meta = scheduler[0]
    identity = meta["run_id"], meta["clock_id"]
    profile = dict(meta["profile"])
    arm = profile["custom_all_reduce"]
    if profile["tensor_parallel"] != 2 or arm not in ("on", "off") or profile["kv_mode"] not in ("resident","cpu-offload"):
        raise ValueError("expected supported TP2 capture with an explicit custom flag")
    host = records(scheduler, identity)
    workers = sorted(workers, key=lambda j: j[0]["device"]["rank"])
    devices = [j[0]["device"] for j in workers]
    if (
        [d["rank"] for d in devices] != [0, 1]
        or len({d["uuid"] for d in devices}) != 2
        or any(
            str(d["uuid"]).lower() in ("", "none", "unknown", "unavailable")
            or not matches_family(d["name"], profile["target"])
            for d in devices
        )
    ):
        raise ValueError("ranks, unique GPU UUIDs or selected GPU family mismatch")
    rank_records = []
    copies = []
    if profile["target"] in CATALOG:
        if len(profile.get("architecture",[]))!=2:
            raise ValueError("missing PCI identity for exact SXM target")
        for device,arch in zip(devices,profile["architecture"],strict=True):
            verify_board(profile["target"],device,arch)
    for journal in workers:
        header = journal[0]
        if header.get("effective_nccl_env") != profile["nccl_env"]:
            raise ValueError("worker effective NCCL environment differs from preflight")
        if header["source_kind"] != meta["source_kind"] or header["attention"] != [profile["attention"]]:
            raise ValueError("source or observed attention backend mismatch")
        worker_steps=[]
        for item in journal:
            if item["kind"]=="copy":
                copy=item["copy"]
                if profile["kv_mode"]!="cpu-offload" or copy.get("rank")!=header["device"]["rank"]:
                    raise ValueError("unexpected copy or rank owner mismatch")
                copies.append(copy)
            else:
                worker_steps.append(item)
        if journal[-1]["kind"]!="sealed":
            raise ValueError("worker journal must end with its seal")
        rows = records(worker_steps, identity)
        if set(rows) != set(host):
            raise ValueError("missing or extra worker step")
        rank_records.append(rows)
    profile.update(devices=devices, gpu=devices[0]["name"])
    allocators = [w[0]["allocator"] for w in workers]
    for alloc, device in zip(allocators, devices, strict=True):
        if alloc["reserved_bytes"] > device["memory_bytes"]:
            raise ValueError("KV reservation exceeds the observed rank memory capacity")
        groups = alloc["groups"]
        if (
            alloc["num_blocks"] != profile["kv_blocks"]
            or len(groups) != 1
            or (
                groups[0]["layers"],
                groups[0]["kv_heads"],
                groups[0]["head_dim"],
                groups[0]["dtype"],
                groups[0]["block_tokens"],
            )
            != (36, 4, 128, "bfloat16", profile["block_size"])
            or groups[0]["layer_page_bytes"] < profile["block_size"] * 2 * 4 * 128 * 2
            or alloc["reserved_bytes"] < alloc["num_blocks"] * 36 * groups[0]["layer_page_bytes"]
        ):
            raise ValueError("worker KV allocation or TP shard geometry mismatch")
    profile["rank_allocator"] = allocators
    cohort = {r["id"] for r in window["requests"]}
    merged = []
    for sid, sch in sorted(host.items()):
        ids = {m["id"] for m in sch["members"]}
        if not ids & cohort:
            continue
        if not ids <= cohort:
            raise ValueError("foreign request in measurement batch")
        ranks = [rows[sid] for rows in rank_records]
        signatures = []
        for rank, item in enumerate(ranks):
            if sorted(tuple(m) for m in item["batch"]) != batch_key(sch["members"]):
                raise ValueError("worker scheduler batch mismatch")
            if not sch["start_ns"] <= item["runner_start_ns"] <= item["runner_end_ns"]:
                raise ValueError("invalid worker host clock or interval")
            check_device_span(item)
            signatures.append(validate_ops(item, rank, arm))
        if signatures[0] != signatures[1]:
            raise ValueError("collective sequence, dimensions or backend differ between ranks")
        critical = max(range(2), key=lambda i: ranks[i]["gpu_ns"])
        chosen = ranks[critical]
        merged.append(
            dict(
                id=sid,
                members=sch["members"],
                start_ns=sch["start_ns"],
                release_ns=sch["release_ns"],
                runner_start_ns=ranks[0]["runner_start_ns"],
                runner_end_ns=ranks[0]["runner_end_ns"],
                critical_rank=critical,
                gpu_ns=chosen["gpu_ns"],
                gpu_start_ns=chosen["gpu_start_ns"],
                gpu_end_ns=chosen["gpu_end_ns"],
                rank_steps=ranks,
                host_start_skew_ns=abs(ranks[1]["runner_start_ns"] - ranks[0]["runner_start_ns"]),
            )
        )
    raw = dict(
        schema=1,
        kind=meta["source_kind"],
        run_id=identity[0],
        clock_id=identity[1],
        profile=profile,
        steps=merged,
        copies=copies,
        **window,
    )
    measured_traces(raw)
    if profile["kv_mode"]=="cpu-offload":
        kv_summary(raw)
    return raw
