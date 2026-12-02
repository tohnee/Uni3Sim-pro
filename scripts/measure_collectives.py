"""Measure the TP2 Qwen trace shapes on real NCCL ranks, or print a CPU-only plan."""

import argparse
import json
import math
import os
import platform
import re
import statistics
import subprocess
import tempfile
from hashlib import sha256
from pathlib import Path


def distribution(values):
    if not values or any(not math.isfinite(x) or x <= 0 for x in values):
        raise ValueError("expected positive finite collective durations")
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "p50_ns": statistics.median(ordered),
        "p95_ns": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "min_ns": ordered[0],
        "max_ns": ordered[-1],
    }


def nccl_settings(environment):
    return {
        key: value
        for key, value in sorted(environment.items())
        if (key.startswith("NCCL_") and key != "NCCL_DEBUG_FILE") or key == "CUDA_VISIBLE_DEVICES"
    }


def comparisons(shapes):
    rows = []
    for s in shapes:
        dist = distribution(s["samples_rank_max_ns"])
        signed = 100 * (s["predicted_ns"] / dist["p50_ns"] - 1)
        rows.append({"shape_id": s["shape_id"], "distribution": dist, "signed_error_pct": signed})
    return {
        "per_shape": rows,
        "mape_vs_hardware_pct": statistics.mean(abs(r["signed_error_pct"]) for r in rows),
    }


def device_family(name, target):
    return target in ("h20", "h200") and bool(
        re.search(r"(?<![a-z0-9])" + target + r"(?![a-z0-9])", name.lower())
    )


def reference_errors(data, names):
    if "training_run_ids" in data:
        return {"status": "service_shapes_have_no_packet_reference"}
    family = data.get("reference_hardware", "").removeprefix("nvidia_")
    if not all(device_family(n, family) for n in names):
        return {"status": "reference_sku_mismatch", "reference_hardware": family}
    return comparisons(data["shapes"])


def plan(run):
    artifact = (run / "interconnect.json").read_bytes()
    graph = json.loads(artifact)
    shapes = []
    for s in graph["shapes"]:
        op = s["operation"]
        nranks = graph["tensor_parallel"]
        if (
            op["ranks"] != list(range(nranks))
            or op["kind"] not in ("all_reduce", "all_gather")
            or op["algorithm"] != "ring"
            or op["payload_bytes"] % 2
        ):
            raise ValueError("expected homogeneous BF16 ring operations on all contiguous local ranks")
        elems = op["payload_bytes"] // 2
        shapes.append(
            {
                "shape_id": s["shape_id"],
                "kind": op["kind"],
                "input_bytes": op["payload_bytes"],
                "input_bf16_elements": elems,
                "output_bf16_elements": elems * (nranks if op["kind"] == "all_gather" else 1),
                "predicted_ns": s["ns"],
            }
        )
    return {
        "schema": 1,
        "world_size": graph["tensor_parallel"],
        "backend": "torch.distributed NCCL",
        "dtype": "bfloat16",
        "source_artifact_sha256": sha256(artifact).hexdigest(),
        "source_commit": graph["source_commit"],
        "reference_hardware": graph["hardware"],
        "predictor": graph["backend"],
        "shapes": shapes,
        "hardware_run_performed": False,
    }


def supplemental_plan(primary, training):
    """Only training inputs determine the extra message sizes; no held-out measurements enter the plan."""
    present = {(s["kind"], s["input_bytes"], primary["dtype"]) for s in primary["shapes"]}
    shapes = {}
    widths = {"bfloat16": 2, "float16": 2, "float32": 4}
    for raw in training:
        for step in raw["steps"]:
            for op in step["rank_steps"][0]["ops"]:
                kind, size, dtype = key = (op["kind"], op["input_bytes"], op["dtype"])
                if key in present or kind not in ("all_gather", "all_reduce"):
                    continue
                n = size // widths[dtype]
                shapes[key] = dict(
                    shape_id=f"{kind}/service/0,1/{size}/{dtype}",
                    kind=kind,
                    dtype=dtype,
                    input_bytes=size,
                    input_elements=n,
                    output_elements=n * (2 if kind == "all_gather" else 1),
                    predicted_ns=None,
                )
    return dict(
        schema=1,
        world_size=2,
        backend=primary["backend"],
        source_artifact_sha256=primary["source_artifact_sha256"],
        training_run_ids=sorted(r["run_id"] for r in training),
        hardware_run_performed=False,
        shapes=[shapes[key] for key in sorted(shapes)],
    )


def save_new(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as fp:
        temp = Path(fp.name)
        json.dump(result, fp, indent=2, allow_nan=False)
        fp.write("\n")
    try:
        os.link(temp, path)
    finally:
        temp.unlink()


def measure(data, warmup, repeats, out):
    import torch
    import torch.distributed as dist

    if not torch.cuda.is_available() or not dist.is_nccl_available():
        raise ValueError("CUDA and a PyTorch build with NCCL are required")
    rank = int(os.environ["RANK"])
    local = int(os.environ["LOCAL_RANK"])
    if (
        int(os.environ["WORLD_SIZE"]) != data["world_size"]
        or int(os.environ["LOCAL_WORLD_SIZE"]) != data["world_size"]
    ):
        raise ValueError("use torchrun on one node with exactly the ranks in the trace")
    torch.cuda.set_device(local)
    dev = torch.device("cuda", local)
    dist.init_process_group("nccl", device_id=dev)
    try:
        for shape in data["shapes"]:
            elements = shape["input_elements"] if "dtype" in shape else shape["input_bf16_elements"]
            output_elements = (
                shape["output_elements"] if "dtype" in shape else shape["output_bf16_elements"]
            )
            inp = torch.empty(elements, dtype=getattr(torch, shape.get("dtype", "bfloat16")), device=dev)
            gathered = shape["kind"] == "all_gather"
            result = torch.empty(output_elements, dtype=inp.dtype, device=dev) if gathered else inp
            events = []
            for iteration in range(warmup + repeats):
                inp.fill_(rank + 1)
                dist.barrier(device_ids=[local])
                torch.cuda.synchronize(dev)
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                # Pre-initialize lazy CUDA events outside the measured interval.
                begin.record()
                end.record()
                end.synchronize()
                begin.record()
                work = (
                    dist.all_gather_into_tensor(result, inp, async_op=True)
                    if gathered
                    else dist.all_reduce(inp, async_op=True)
                )
                work.wait()  # order the timing stream after the NCCL stream
                end.record()
                end.synchronize()
                if iteration >= warmup:
                    events.append(round(begin.elapsed_time(end) * 1e6))
            world = data["world_size"]
            if gathered:
                reference = torch.arange(1, world + 1, device=dev, dtype=inp.dtype)[:, None]
                valid = (result.view(world, -1) == reference).all()
            else:
                valid = (result == world * (world + 1) // 2).all()
            flag = valid.to(torch.int32)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            if not flag.item():
                raise ValueError("collective output failed the rank contribution check")
            all_samples = [None] * world
            dist.all_gather_object(all_samples, events)
            shape["samples_by_rank_ns"] = all_samples
            shape["samples_rank_max_ns"] = [max(v) for v in zip(*all_samples, strict=True)]
        prop = torch.cuda.get_device_properties(local)
        identities = [None] * data["world_size"]
        dist.all_gather_object(
            identities,
            {
                "rank": rank,
                "device": local,
                "name": prop.name,
                "uuid": str(getattr(prop, "uuid", "unknown")),
                "memory_bytes": prop.total_memory,
            },
        )
        if rank == 0:

            def smi(*args):
                try:
                    return subprocess.check_output(["nvidia-smi", *args], text=True).strip()
                except (OSError, subprocess.CalledProcessError):
                    return None

            data.update(
                hardware_run_performed=True,
                hardware=identities,
                versions={
                    "torch": str(torch.__version__),
                    "cuda": torch.version.cuda,
                    "nccl": torch.cuda.nccl.version(),
                    "host": platform.platform(),
                },
                gpu_inventory=smi(
                    "--query-gpu=uuid,name,driver_version,clocks.sm,clocks.mem", "--format=csv"
                ),
                topology=smi("topo", "-m"),
                nccl_env=nccl_settings(os.environ),
                host_boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                driver=smi("--query-gpu=driver_version", "--format=csv,noheader").splitlines()[0],
                warmup=warmup,
                repeats=repeats,
                timing="CUDA event interval across NCCL stream completion, rank max per iteration",
                comparisons=reference_errors(data, [d["name"] for d in identities]),
            )
            save_new(out, data)
    finally:
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plan", action="store_true")
    p.add_argument(
        "--service-training",
        type=Path,
        nargs=2,
        help="measure only additional shapes from both training arms",
    )
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--repeats", type=int, default=100)
    a = p.parse_args()
    if a.warmup < 1 or a.repeats < 1:
        p.error("warmup and repeats must be positive")
    if a.out.exists():
        p.error("output already exists")
    data = plan(a.run)
    if a.service_training:
        data = supplemental_plan(data, [json.loads(p.read_text()) for p in a.service_training])
        if not data["shapes"]:
            p.error("no additional training shapes require measurement")
    if a.plan:
        save_new(a.out, data)
    else:
        measure(data, a.warmup, a.repeats, a.out)


if __name__ == "__main__":
    main()
