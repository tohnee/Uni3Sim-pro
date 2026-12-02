"""Adapter to the pinned ProtoBridge gpu-cluster-sim executable (ns-3.47)."""

import math
import os
import subprocess
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from .fabric import FEC, REV, SOURCE, Unavailable
from .metrics import integer


def parse_result(stdout):
    lines = stdout.splitlines()
    if lines.count("RESULT_START") != 1 or lines.count("RESULT_END") != 1:
        raise ValueError("missing or duplicate native result block")
    values = {}
    for line in lines[lines.index("RESULT_START") + 1 : lines.index("RESULT_END")]:
        key, sep, val = line.partition("=")
        if not sep or key in values:
            raise ValueError("invalid or duplicate native result field")
        values[key] = int(val) if val.isdecimal() else val
    if (
        values.get("status") != "complete"
        or values.get("permanentLosses") != 0
        or type(values.get("simTimeNs")) is not int
        or values["simTimeNs"] <= 0
    ):
        raise Unavailable(
            f"native status={values.get('status')}, permanent losses={values.get('permanentLosses')}, "
            f"retransmissions={values.get('retransmittedPackets')}; no finite completed observation"
        )
    return values


def native_input(op, design):
    """Same link settings for the delegate injector and the generic transaction stencil."""
    if design.lanes > 64:
        raise Unavailable("the pinned packet topology helper supports at most 64 lanes per logical link")
    if design.ber and design.fec == "none" and design.retry == "none":
        raise Unavailable("the native endpoint requires FEC or LLR for a positive BER")
    topo = design.physical_topology(op)
    n, k, t = FEC[design.fec] if design.fec != "none" else FEC["rs544"]
    retry = "gobackn" if design.retry == "none" else design.retry
    profile = "configs/protocol_profiles/h200-ll128.profile"
    settings = {
        "profile": profile,
        "bandwidthGbps": design.lane_gbps,
        "numLanes": design.lanes,
        "linksPerGpu": design.lanes,
        "latencyNs": design.link_ns,
        "vcCredits": design.credits,
        "berIntraNodeElectrical": design.ber,
        "berIntraRackElectrical": design.ber,
        "berInterRackOptical": design.ber,
        "fecEnabled": int(design.fec != "none"),
        "fecN": n,
        "fecK": k,
        "fecT": t,
        "llrEnabled": int(design.retry != "none"),
        "llrMode": retry,
    }
    cfg = ["[stack]", *(f"{key} = {value}" for key, value in settings.items()), "", "[op]"]
    args = [
        f"--numGpus={len(op.ranks)}",
        f"--dataSize={op.native_bytes}",
        f"--topology={topo}",
        f"--vcCredits={design.credits}",
        f"--llrBufferSize={design.retry_entries}",
        f"--llrMode={retry}",
        f"--fecEnabled={int(design.fec != 'none')}",
        f"--ber={design.ber}",
    ]
    if design.background_gbps:
        interval = max(1, math.ceil(4096 * 8 / design.background_gbps))
        args.extend(
            [
                "--bgP2pEnabled=1",
                "--bgP2pSrc=0",
                "--bgP2pDst=1",
                "--bgP2pStartTimeNs=0",
                "--bgP2pSizeBytes=4096",
                f"--bgP2pIntervalNs={interval}",
            ]
        )
    if op.kind in {"send_recv", "remote_read"}:
        cfg.extend(
            [
                "param.N = numGpus",
                "replicate.gpu = 0 .. 0",
                "startup = 0",
                f"per_step_delay = {design.remote_service_ns if op.kind == 'remote_read' else 0}",
            ]
        )
        legs = (
            [(0, 1, op.payload_bytes)] if op.kind == "send_recv" else [(0, 1, 64), (1, 0, op.payload_bytes)]
        )
        for i, (src, dst, size) in enumerate(legs):
            cfg.extend(
                [
                    f"transfer.{i}.kind = DATA",
                    f"transfer.{i}.src = {src}",
                    f"transfer.{i}.dst = {dst}",
                    f"transfer.{i}.bytes = {size}",
                    f"transfer.{i}.vc = 0",
                ]
            )
        cfg.append("complete = all")
        args += ["--collective=p2p", "--algorithm=p2p"]
    else:
        algorithm = "collnetdirect" if op.kind == "all_to_all" and topo == "switched" else op.algorithm
        if algorithm == "pairwise":
            algorithm = "fullmesh"
        cfg.extend(
            [f"collective = {op.kind.replace('_', '')}", f"algorithm = {algorithm}", f"topology = {topo}"]
        )
        if op.kind == "all_to_all":
            args.append(f"--startupAlltoAll={op.startup_ns}")
    return "\n".join(cfg) + "\n", args


class PacketEngine:
    def __init__(self, binary, timeout=60):
        self.binary = Path(binary).resolve()
        if not self.binary.is_file() or not os.access(self.binary, os.X_OK):
            raise ValueError("build native gpu-cluster-sim with scripts/build_interconnect.py")
        self.timeout = timeout
        self.binary_sha256 = sha256(self.binary.read_bytes()).hexdigest()
        self._cached = lru_cache(maxsize=8192)(self._execute)

    def run(self, op, design, seed=1):
        integer(seed, "ns-3 RngRun", 1)
        result = self._cached(op, design, seed)
        return result

    def _execute(self, op, design, seed):
        cfg, args = native_input(op, design)
        with TemporaryDirectory() as tmp:
            config = Path(tmp) / "operation.cfg"
            config.write_text(cfg)
            start = perf_counter_ns()
            try:
                proc = subprocess.run(
                    [str(self.binary), "--protocolConfig=" + str(config), *args, f"--RngRun={seed}"],
                    cwd=SOURCE,
                    text=True,
                    check=False,
                    capture_output=True,
                    timeout=self.timeout,
                )
            except subprocess.TimeoutExpired as exc:
                raise Unavailable("native packet wall-time budget exceeded") from exc
            wall = perf_counter_ns() - start
        if proc.returncode:
            raise ValueError("native injector failed: " + (proc.stderr or proc.stdout)[-900:])
        raw = parse_result(proc.stdout)
        if (
            raw["numGpus"] != len(op.ranks)
            or raw["dataSize"] != op.native_bytes
            or raw["topology"] != design.physical_topology(op)
            or raw["bandwidthGbps"] != design.lane_gbps
        ):
            raise ValueError("native result disagrees with selected design")
        counters = {
            k: v
            for k, v in raw.items()
            if k.startswith(("endpoint", "switch", "fec", "retry", "retrans", "permanent", "bgP2p"))
        }
        return {
            "ns": raw["simTimeNs"],
            "wall_ns": wall,
            "raw": raw,
            "counters": counters,
            "seed": seed,
            "rank_map": list(op.ranks),
            "source_commit": REV,
            "binary_sha256": self.binary_sha256,
            "config": cfg,
            "arguments": args + [f"--RngRun={seed}"],
            "effective_config": next(row for row in proc.stdout.splitlines() if row.startswith("CONFIG:")),
        }
