"""Replace a native communication prediction before the kernel DAG is scheduled."""

import json
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from .fabric import REV, ROOT, Fabric, Operation, estimate
from .packet import PacketEngine


def default_binary():
    paths = list((ROOT / "runs/protobridge-bin/scratch").glob("*gpu-cluster-sim*"))
    if len(paths) != 1:
        raise ValueError("build the pinned packet simulator using scripts/build_interconnect.py")
    return paths[0]


def operation_key(op):
    group = ",".join(map(str, op.ranks))
    return f"{op.kind}/{op.algorithm}/{group}/{op.payload_bytes}"


@lru_cache(maxsize=1)
def context(path):
    spec = json.loads(Path(path).read_text())
    return (
        spec,
        Fabric(**spec["design"]),
        PacketEngine(spec["binary"]) if spec["backend"] == "packet" else None,
        {},
    )


def predict_kernel(predictor, kernel, hardware, path):
    from src.kernel.predictors.common import prediction_from_ns

    spec, design, engine, seen = context(path)
    transfer = kernel.transfer
    if (
        hardware.hardware_id != "nvidia_h200"
        or transfer.link != "nvlink"
        or transfer.bytes_semantics != "per_rank_input"
        or transfer.algorithm != "ring"
        or transfer.operation not in {"all_reduce", "all_gather"}
        or tuple(transfer.participants) != (0, 1)
        or tuple(transfer.ring_order) != (0, 1)
    ):
        raise ValueError("TP2 calibration requires the H200 NVLink ring lowering and per-rank input bytes")
    op = Operation(transfer.operation, transfer.algorithm, tuple(transfer.participants), transfer.bytes)
    key = operation_key(op)
    # The upstream path binds concrete operand reads/writes on every call. Retain this
    # contract even when a different provider supplies the only charged elapsed time.
    original = predictor._analytical_roofline(kernel, hardware)
    if key not in seen:
        shape = {
            "shape_id": key,
            "operation": asdict(op),
            "native_bytes": op.native_bytes,
            "logical_tx_bytes": op.logical_tx_bytes,
        }
        if spec["backend"] != "roofline":
            shape["original_roofline_ns"] = round(original.t_total_s * 1e9)
        if spec["backend"] == "roofline":
            cost = round(original.t_total_s * 1e9)
        elif engine is not None:
            shape["packet"] = engine.run(op, design, spec["seed"])
            cost = shape["packet"]["ns"]
        else:
            cost = estimate(op, design)
        shape["ns"] = seen[key] = cost
        with Path(spec["journal"]).open("a") as stream:
            stream.write(json.dumps(shape, allow_nan=False) + "\n")
    return original if spec["backend"] == "roofline" else prediction_from_ns(seen[key], "communication")


def report(result, design, mode, journal, seed):
    raw = [json.loads(row) for row in Path(journal).read_text().splitlines()]
    shapes = {row["shape_id"]: row for row in raw}
    steps = []
    for step in result["execution_artifact"]["steps"]:
        prices = {p["call_id"]: p["t_total_s"] for p in step["predictions"]}
        intervals = {i["call_id"]: i for i in step["execution_timeline"]["intervals"]}
        calls = []
        network_s = 0.0
        for call in step["kernel_plan"]["calls"]:
            t = call["kernel_spec"].get("transfer")
            if not t:
                continue
            op = Operation(t["operation"], t["algorithm"], tuple(t["participants"]), t["bytes"])
            key = operation_key(op)
            ident = call["call_id"]
            duration = prices[ident]
            if key not in shapes or abs(shapes[key]["ns"] - duration * 1e9) > 1:
                raise ValueError("kernel prediction did not use the selected interconnect provider")
            interval = intervals[ident]
            calls.append(
                {
                    "id": ident,
                    "shape_id": key,
                    "ns": round(duration * 1e9),
                    "start_ns": round(interval["start_time_s"] * 1e9),
                    "end_ns": round(interval["end_time_s"] * 1e9),
                    "resources": interval["reserved_resource_ids"],
                }
            )
            network_s += duration
        steps.append(
            {
                "id": step["step_id"],
                "calls": calls,
                "network_ns": round(network_s * 1e9),
                "duration_ns": round(step["timing"]["step_wall_s"] * 1e9),
            }
        )
    return {
        "schema": 1,
        "backend": mode,
        "source_commit": REV,
        "design": asdict(design),
        "seed": seed,
        "hardware": "nvidia_h200",
        "tensor_parallel": 2,
        "shapes": list(shapes.values()),
        "steps": steps,
        "kernel_count": sum(len(s["calls"]) for s in steps),
        "status": "cpu_simulation",
    }
