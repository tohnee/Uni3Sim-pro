"""Operation, calibration anchor, shared-resource timeline and two-stage design search."""

import json
import subprocess
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import median

from .fabric import REV, ROOT, SOURCE, Fabric, Operation, Unavailable, estimate
from .fabric_native import default_binary
from .fabric_search import search
from .fabric_timeline import timeline
from .metrics import integer
from .packet import PacketEngine, parse_result


def configure(commands):
    sub = commands.add_parser("fabric", help=__doc__).add_subparsers(dest="fabric_cmd", required=True)
    pair = sub.add_parser("compare", help="attribute two matched native Qwen schedules")
    for param in ("run", "reference", "out"):
        pair.add_argument("--" + param, type=Path, required=True)
    for name in ("op", "timeline", "sweep", "profiles", "anchors", "ablation"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--packet-binary", type=Path)
        p.add_argument("--seed", type=int, default=1)
        p.add_argument("--timeout", type=float, default=60, help="wall seconds per native simulation")
        if name in ("op", "timeline", "profiles", "ablation"):
            p.add_argument("--input", type=Path, required=True)
        if name in ("op", "timeline"):
            p.add_argument("--design", type=Path, default=ROOT / "config/interconnect-h200.json")
            p.add_argument("--backend", choices=("baseline", "surrogate", "packet"), default="surrogate")
        if name == "sweep":
            p.add_argument("--grid", type=Path, required=True)
            p.add_argument("--run", type=Path, required=True)
            p.add_argument("--scope", choices=("top", "all"), default="top")
            p.add_argument("--packet-budget", type=int)
            p.add_argument(
                "--holdout", type=int, default=0, help="additional random controls outside the shortlist"
            )
            p.add_argument("--workers", type=int, default=1, help="independent native processes")


def profile_run(engine, row, seed):
    args = {**row["arguments"], "RngRun": seed}
    cmd = [str(engine.binary), *(f"--{k}={v}" for k, v in args.items())]
    try:
        p = subprocess.run(
            cmd, cwd=SOURCE, check=False, capture_output=True, text=True, timeout=engine.timeout
        )
    except subprocess.TimeoutExpired as exc:
        raise Unavailable("profile simulation exceeded its wall-time budget") from exc
    if p.returncode:
        raise ValueError(row["id"] + " native profile failed: " + (p.stderr or p.stdout)[-600:])
    result = parse_result(p.stdout)
    if any(result.get(k) != v for k, v in row["expect"].items()):
        raise ValueError(f"{row['id']}: profile output disagrees with declared hardware or operation")
    return {
        "id": row["id"],
        "arguments": args,
        "result": result,
        "ns": result["simTimeNs"],
        "effective_config": next(line for line in p.stdout.splitlines() if line.startswith("CONFIG:")),
    }


def ablate(study, engine, first_seed):
    repeats = integer(study["repetitions"], "seed repetitions", 1)
    rows = []
    for case in study["cases"]:
        op = Operation(**study["operations"][case["operation"]])
        design = Fabric(**case["fabric"])
        row = {
            "id": case["id"],
            "operation": asdict(op),
            "design": asdict(design),
            "trials": [],
            "baseline_ns": estimate(op, design, "baseline"),
        }
        try:
            row["surrogate_ns"] = estimate(op, design)
        except Unavailable as exc:
            row.update(surrogate_ns=None, surrogate_reason=str(exc))
        for seed in range(first_seed, first_seed + repeats):
            try:
                result = engine.run(op, design, seed)
                trial = {"ns": result["ns"], "counters": result["counters"]}
            except Unavailable as exc:
                trial = {"ns": None, "reason": str(exc)}
            row["trials"].append({"seed": seed, **trial})
        times = [t["ns"] for t in row["trials"] if t["ns"] is not None]
        row.update(completed=len(times), packet_median_ns=median(times) if times else None)
        rows.append(row)
    return {
        "cases": rows,
        "source_commit": REV,
        "binary_sha256": engine.binary_sha256,
        "hardware_measured_locally": False,
    }


def execute(a):
    from .__main__ import read, save

    if a.fabric_cmd == "compare":
        from .fabric_compare import compare

        save(a.out, compare(a.run, a.reference))
        print(a.out)
        return
    if a.seed < 1 or not 0 < a.timeout < float("inf"):
        raise ValueError("seed and timeout must be positive")
    kind = a.fabric_cmd
    native = kind in ("anchors", "profiles", "sweep", "ablation") or a.backend == "packet"
    engine = PacketEngine(a.packet_binary or default_binary(), a.timeout) if native else None
    if kind == "sweep":
        result = search(
            read(a.grid),
            a.run,
            a.out,
            engine.run,
            scope=a.scope,
            budget=a.packet_budget,
            holdout=a.holdout,
            seed=a.seed,
            workers=a.workers,
            packet_metadata={"binary_sha256": engine.binary_sha256, "timeout_s": a.timeout},
        )
        print(json.dumps(result, allow_nan=False))
        return
    if kind == "ablation":
        result = ablate(read(a.input), engine, a.seed)
    elif kind in ("profiles", "anchors"):
        config = "configs/protocol_configs/h200-ring-allreduce.cfg"
        if kind == "anchors":
            measured = [(1048576, 37.24), (268435456, 1347.65)]
            specs = [
                {
                    "id": f"h200-{size}",
                    "arguments": {"numGpus": 8, "dataSize": size, "protocolConfig": config},
                    "expect": {"topology": "ring", "numGpus": 8, "dataSize": size},
                }
                for size, _ in measured
            ]
        else:
            specs = read(a.input)
        rows = [profile_run(engine, row, a.seed) for row in specs]
        result = {
            "source_commit": REV,
            "binary_sha256": engine.binary_sha256,
            "rows": rows,
            "hardware_measured_locally": False,
        }
        if kind == "anchors":
            for row, (_, ref) in zip(rows, measured, strict=True):
                row.update(reference_us=ref, signed_error_pct=100 * (row["ns"] / 1000 / ref - 1))
            result.update(
                reference=config,
                config_sha256=sha256((SOURCE / config).read_bytes()).hexdigest(),
                reference_role="authors published calibration anchors",
            )
    else:
        design = Fabric(**read(a.design))
        data = read(a.input)

        def price(op):
            return engine.run(op, design, a.seed)["ns"] if engine else estimate(op, design, a.backend)

        if kind == "timeline":
            result = timeline(data, price)
        else:
            op = Operation(**data)
            result = {
                "operation": asdict(op),
                "native_bytes": op.native_bytes,
                "logical_tx_bytes": op.logical_tx_bytes,
                "ns": price(op),
            }
            if engine:
                result["packet"] = engine.run(op, design, a.seed)
        result.update(design=asdict(design), backend=a.backend, source_commit=REV)
    save(a.out, result)
    print(a.out)
