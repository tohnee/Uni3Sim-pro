"""Serving communication contract. Times are ns, rates are single-direction Gb/s."""

import math
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .metrics import integer

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "upstream/uni3sim"
SOURCE = UPSTREAM / "third_party/protobridge"
REV = "408d4703a86535dc6d2242a88fa64036b6ea92bd"
FEC = {"none": (0, 0, 0), "rs528": (528, 514, 7), "rs544": (544, 514, 15), "rs576": (576, 514, 31)}
ALGORITHMS = {
    "all_reduce": {"ring", "tree"},
    "all_gather": {"ring", "nvls"},
    "all_to_all": {"pairwise"},
    "send_recv": {"direct"},
    "remote_read": {"request_response"},
}


@dataclass(frozen=True)
class Operation:
    kind: str
    algorithm: str
    ranks: tuple[int, ...]
    payload_bytes: int

    def __post_init__(self):
        if self.algorithm not in ALGORITHMS.get(self.kind, ()):
            raise ValueError(f"unsupported operation and algorithm: {self.kind}/{self.algorithm}")
        object.__setattr__(self, "ranks", tuple(self.ranks))
        if (
            not 2 <= len(self.ranks) <= 65535
            or any(type(x) is not int or x < 0 for x in self.ranks)
            or len(set(self.ranks)) != len(self.ranks)
        ):
            raise ValueError("expected unique nonnegative rank IDs")
        if self.kind in {"remote_read", "send_recv"} and len(self.ranks) != 2:
            raise ValueError("a point-to-point operation has exactly two endpoints")
        integer(self.payload_bytes, "per-rank input or point-to-point payload", 1)
        if self.kind == "all_reduce" and self.payload_bytes < len(self.ranks):
            raise ValueError("sub-byte allreduce rank partitions are outside the common injector contract")
        if self.native_bytes >= 2**64:
            raise ValueError("native message exceeds uint64")

    @property
    def native_bytes(self):
        return self.payload_bytes * (len(self.ranks) if self.kind == "all_gather" else 1)

    @property
    def logical_tx_bytes(self):
        """Algorithm payload summed over sending ranks, before framing and retry.
        NVLS uses a switch; report source rank ingress only (one contribution per rank).
        """
        n = len(self.ranks)
        return {
            "all_reduce": 2 * (n - 1) * self.payload_bytes,
            "all_gather": self.native_bytes * (1 if self.algorithm == "nvls" else n - 1),
            "all_to_all": (n - 1) * self.payload_bytes,
            "send_recv": self.payload_bytes,
            "remote_read": 64 + self.payload_bytes,
        }[self.kind]

    @property
    def phases(self):
        n = len(self.ranks)
        if self.algorithm == "tree":
            return 2 * math.ceil(math.log2(n))
        if self.algorithm == "nvls":
            return 2
        if self.kind == "all_reduce":
            return 2 * (n - 1)
        return n - 1 if self.kind in {"all_gather", "all_to_all"} else 1

    @property
    def startup_ns(self):
        if self.kind in {"send_recv", "remote_read"}:
            return 0
        if self.algorithm == "nvls":
            return 23000
        if self.kind == "all_to_all":
            return 46000
        return 15000 if self.native_bytes < 8192 else (25000 if self.native_bytes < 2097152 else 46000)


@dataclass(frozen=True)
class Fabric:
    lane_gbps: int = 170
    lanes: int = 18
    link_ns: int = 400
    credits: int = 64
    ber: float = 0.0
    fec: str = "none"
    retry: str = "none"
    retry_entries: int = 1000
    remote_service_ns: int = 0
    topology: str = "auto"
    background_gbps: int = 0

    def __post_init__(self):
        for name in ("lane_gbps", "lanes", "link_ns", "credits", "retry_entries", "remote_service_ns"):
            integer(getattr(self, name), name, 0 if name in {"retry_entries", "remote_service_ns"} else 1)
        if (
            type(self.ber) not in (int, float)
            or not math.isfinite(self.ber)
            or not 0 <= self.ber < 1
            or self.fec not in FEC
            or self.retry not in ("none", "sack", "gobackn")
        ):
            raise ValueError("invalid BER, FEC or replay policy")
        integer(self.background_gbps, "offered background Gb/s", 0)
        if self.topology not in ("auto", "ring", "switched", "fullmesh"):
            raise ValueError("unknown physical topology")

    def physical_topology(self, op):
        default = "ring" if op.algorithm == "ring" else "switched"
        actual = default if self.topology == "auto" else self.topology
        if op.algorithm in ("tree", "nvls") and actual != "switched":
            raise ValueError(f"{op.algorithm} requires the switched injector")
        if op.kind in ("all_to_all", "send_recv", "remote_read") and actual == "ring":
            raise ValueError("this P2P/all-to-all profile requires direct or switched peer reachability")
        return actual


@lru_cache(maxsize=1)
def upstream_model():
    if not (SOURCE / "surrogate").is_dir():
        raise ValueError("restore the pinned source with scripts/bootstrap.py")
    if str(UPSTREAM) not in sys.path:
        sys.path.insert(0, str(UPSTREAM))
    from src.kernel.predictors.protobridge.upstream import (
        load_upstream_module_and_verify_license,
    )

    return load_upstream_module_and_verify_license()


@lru_cache(maxsize=512)
def _model(kind, algorithm, gbps, lanes, link_ns):
    wb = upstream_model()
    factory = {"tree": wb.make_h200_tree_theory, "nvls": wb.make_h200_nvls_theory}.get(algorithm)
    if factory is None:
        factory = {
            "send_recv": wb.make_h200_sendrecv_theory,
            "all_to_all": wb.make_h200_alltoall_theory,
        }.get(kind, wb.make_h200_ring_theory)
    scale = gbps * lanes / (170 * 18)
    delay = link_ns / 400
    return factory(
        ring_bw_bytes_per_us=177000 * scale,
        tree_bw_per_level_bytes_per_us=308300 * scale,
        nvls_bw_bytes_per_us=535500 * scale,
        packet_bw_bytes_per_us=177000 * scale,
        link_latency_us=link_ns / 1000,
        t_min_switch_us=1.06 * delay,
        credit_bdp_ring_packets=91.5 * scale * delay,
        credit_bdp_tree_packets=35.5 * scale * delay,
        num_lanes=lanes,
    )


class Unavailable(ValueError):
    """A candidate with no finite completion must not enter latency rankings."""


def estimate(op, fabric, backend="surrogate"):
    topology = fabric.physical_topology(op)
    if backend not in {"baseline", "surrogate"}:
        raise ValueError("unknown analytical interconnect backend")
    if op.kind == "remote_read":
        request = Operation("send_recv", "direct", op.ranks, 64)
        response = Operation("send_recv", "direct", op.ranks[::-1], op.payload_bytes)
        return (
            estimate(request, fabric, backend)
            + fabric.remote_service_ns
            + estimate(response, fabric, backend)
        )
    if backend == "baseline":
        participants = 1 if op.kind == "send_recv" else len(op.ranks)
        return math.ceil(
            op.startup_ns
            + op.phases * fabric.link_ns
            + op.logical_tx_bytes * 8 / (participants * fabric.lane_gbps * fabric.lanes)
        )
    model = _model(op.kind, op.algorithm, fabric.lane_gbps, fabric.lanes, fabric.link_ns)
    alg = op.algorithm if op.algorithm in {"tree", "nvls"} else "ring"
    descriptor = (
        None
        if fabric.topology == "auto"
        else upstream_model().make_topology_from_family(
            topology, len(op.ranks), links_per_gpu=fabric.lanes, per_link_gbps=fabric.lane_gbps / 8
        )
    )
    n, k, t = FEC[fabric.fec] if fabric.fec != "none" else FEC["rs544"]
    duration = model.predict(
        op.native_bytes,
        len(op.ranks),
        alg,
        fabric.credits,
        ber=fabric.ber,
        startup_us=op.startup_ns / 1000,
        collective=op.kind.replace("_", ""),
        fec_enabled=fabric.fec != "none",
        fec_n=n,
        fec_k=k,
        fec_t=t,
        llr_enabled=fabric.retry != "none",
        retry_mode="gobackn" if fabric.retry == "none" else fabric.retry,
        retry_buffer_entries=fabric.retry_entries,
        strict_reliability=True,
        competing_bw=fabric.background_gbps / 8,
        topology=descriptor,
    )
    if not math.isfinite(duration) or duration <= 0:
        raise Unavailable("upstream surrogate predicts no finite reliable completion")
    return math.ceil(duration * 1000)
