"""Replay one saved decode batch's exact message types and bytes over CPU Gloo."""

import argparse
import gzip
import json
import os
import platform
import socket
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile

from uni3sim_pro.tp8_price_audit import audit_prices

ROOT = Path(__file__).resolve().parents[1]


def decode(model):
    src = ROOT / "evidence" / "tp8-calibration" / model / "raw.zip"
    with ZipFile(src) as f:
        replay = json.loads(f.read(f"{model}/train-allowed/observed/replay.json"))
    steps = replay["fixed"]["steps"]
    i, s = next(
        (i, s)
        for i, s in enumerate(steps)
        if len(s["members"]) == 1 and s["members"][0]["phase"] == "decode"
    )
    graph = [
        {"name": e["name"], "operation": e["operation"]}
        for e in s["resource_timeline"]["events"]
        if e["operation"]
    ]
    return graph, {
        "batch_index": i,
        "members": s["members"],
        "model": replay["model"],
        "revision": replay["revision"],
        "schedule_sha256": replay["schedule_sha256"],
    }


def collective(torch, dist, kind, size, base):
    r = dist.get_rank()
    buf = torch.full((size,), r + 1, dtype=torch.uint8)
    if kind == "all_reduce":
        start = perf_counter_ns()
        dist.all_reduce(buf)
        end = perf_counter_ns()
        correct = torch.all(buf == 36).item()
    elif kind == "all_gather":
        dest = [torch.empty_like(buf) for _ in range(8)]
        start = perf_counter_ns()
        dist.all_gather(dest, buf)
        end = perf_counter_ns()
        correct = all(torch.all(d == i).item() for i, d in enumerate(dest, 1))
    else:
        raise ValueError("expected AR/AG")
    if not correct:
        raise ValueError("incorrect collective values")
    return {
        "kind": kind,
        "payload_bytes": size,
        "ranks": list(range(8)),
        "dtype": "uint8",
        "backend": "torch_gloo",
        "start_ns": start - base,
        "end_ns": end - base,
    }


def worker(out):
    import torch
    import torch.distributed as dist

    dist.init_process_group(backend="gloo")
    try:
        if dist.get_world_size() != 8:
            raise ValueError("expected 8 processes")
        r = dist.get_rank()
        raw = {}
        result = {
            "source_kind": "cpu_gloo",
            "gpu_run_performed": False,
            "models": {},
            "platform": platform.system(),
            "machine": platform.machine(),
            "torch": str(torch.__version__),
            "scope": "structure-driven byte tensors, each distinct pair of operation and size warmed once, host wall time",
        }
        for model in ("ds41", "qwen4"):
            graph, info = decode(model)
            sizes = [
                (e["operation"]["kind"], e["operation"]["payload_bytes"]) for e in graph
            ]
            for k, n in sorted(set(sizes)):
                collective(torch, dist, k, n, 0)
            dist.barrier()
            base = perf_counter_ns()
            events = [collective(torch, dist, k, n, base) for k, n in sizes]
            row = {"rank": r, "pid": os.getpid(), "events": events, "batch_index": 0}
            stash = [None] * 8 if r == 0 else None
            dist.gather_object(row, stash, dst=0)
            if r == 0:
                count = len({w.pop("pid") for w in stash})
                if count != 8:
                    raise ValueError("expected 8 different worker processes")
                result["process_count"] = count
                raw[model] = {"graph": graph, "ranks": stash}
                result["models"][model] = {
                    **info,
                    "audit": audit_prices([graph], [stash]),
                    "all_tensors_verified": True,
                }
        if r == 0:
            out.mkdir(parents=True, exist_ok=False)
            (out / "raw.json.gz").write_bytes(
                gzip.compress(json.dumps(raw, separators=(",", ":")).encode(), mtime=0)
            )
            (out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    out = args.out.resolve()
    if out.exists():
        p.error("expected a new destination")
    if args.worker:
        worker(out)
        return
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--master-addr=127.0.0.1",
            f"--master-port={port}",
            "--nproc-per-node=8",
            "-m",
            "scripts.probe_tp8_prices",
            "--out",
            str(out),
            "--worker",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
