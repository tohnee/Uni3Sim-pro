"""Screen designs against a locked synchronous batch, then audit configurations with ns-3."""

import gzip
import json
import math
import random
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from itertools import pairwise, product
from pathlib import Path
from time import perf_counter

from .fabric import REV, Fabric, Operation, Unavailable, estimate
from .metrics import integer

OBJECTIVES = ("tpot_ns", "paper_tgs")


class ServiceTemplate:
    """Residual of each measured simulation step plus re-priced, serialized network calls."""

    def __init__(self, report, trace):
        self.operations = {row["shape_id"]: Operation(**row["operation"]) for row in report["shapes"]}
        self.steps = []
        requests = trace["requests"]
        if not requests or len(report["steps"]) < 2 or trace["window_start_ns"] != 0:
            raise ValueError("a closed synchronous batch needs at least two output steps")
        order = [s["id"] for s in report["steps"]]
        for request in requests:
            records = request["steps"]
            if (
                request["issue_ns"] != 0
                or [s["step_id"] for s in records] != order
                or request["chunks"] != [[s["end_ns"], 1] for s in records]
                or records[0]["start_ns"] != 0
                or records[-1]["end_ns"] != request["complete_ns"]
                or any(a["end_ns"] != b["start_ns"] for a, b in pairwise(records))
            ):
                raise ValueError(
                    "template requires co-arrival and one output per request in each consecutive step"
                )
        self.cards = trace["allocated_gpus"]
        self.batch = len(requests)
        self.prompt_tokens = sum(q["input_tokens"] for q in requests)
        for reported, actual in zip(report["steps"], requests[0]["steps"], strict=True):
            calls = sorted(reported["calls"], key=lambda c: (c["start_ns"], c["end_ns"]))
            residual = reported["duration_ns"] - reported["network_ns"]
            if (
                not calls
                or residual < 0
                or abs(actual["end_ns"] - actual["start_ns"] - reported["duration_ns"]) > 1
                or any(a["end_ns"] > b["start_ns"] for a, b in pairwise(calls))
            ):
                raise ValueError("network intervals must be serial and match the input trace")
            self.steps.append((residual, Counter(c["shape_id"] for c in calls)))

    def project(self, prices):
        elapsed = [base + sum(prices[key] * n for key, n in counts.items()) for base, counts in self.steps]
        tpot = sum(elapsed[1:]) / (len(elapsed) - 1)
        output_tokens = self.batch * len(elapsed)
        rate = 1e9 / (sum(elapsed) * self.cards)
        return {
            "ttft_ns": elapsed[0],
            "tpot_ns": tpot,
            "interactivity_tok_s": 1e9 / tpot,
            "output_tok_s_gpu": rate * output_tokens,
            "paper_tgs": rate * (self.prompt_tokens + output_tokens),
        }


def designs(base, axes):
    groups = []
    controlled = set()
    for axis in axes:
        if isinstance(axis, dict) and len(axis) == 1:
            key, options = next(iter(axis.items()))
            variants = [{key: option} for option in options]
        elif isinstance(axis, list):
            variants = axis
        else:
            raise ValueError("each axis is a parameter array or a list of coupled choices")
        if not variants or not variants[0]:
            raise ValueError("empty design axis")
        keys = set(variants[0])
        if (
            controlled & keys
            or any(set(c) != keys for c in variants)
            or len({json.dumps(c, sort_keys=True) for c in variants}) != len(variants)
        ):
            raise ValueError("duplicate design choices or overlapping parameters")
        controlled.update(keys)
        groups.append(variants)
    for combination in product(*groups):
        settings = base.copy()
        for variant in combination:
            settings.update(variant)
        yield Fabric(**settings)


def shortlist(rows, fraction):
    if not 0 < fraction <= 1:
        raise ValueError("top_fraction must be in (0,1]")
    eligible = [r for r in rows if r["proxy"] is not None]
    k = math.ceil(len(eligible) * fraction)
    by_decode = sorted(eligible, key=lambda r: (r["proxy"]["tpot_ns"], r["id"]))[:k]
    by_tgs = sorted(eligible, key=lambda r: (-r["proxy"]["paper_tgs"], r["id"]))[:k]
    return list(dict.fromkeys(row["id"] for pair in zip(by_decode, by_tgs) for row in pair))


def ordering(pairs):
    """Count strict comparable pairs, excluding ties on either axis, in O(n log n)."""
    hist = Counter(y for _, y in pairs)
    index = {y: i for i, y in enumerate(sorted(hist), 1)}
    tree = [0] * (len(index) + 1)
    agree = comparable = 0
    seen = 0

    def prefix(idx):
        n = 0
        while idx:
            n += tree[idx]
            idx -= idx & -idx
        return n

    from itertools import groupby

    for _, group in groupby(sorted(pairs), key=lambda item: item[0]):
        ys = [index[y] for _, y in group]
        for y in ys:
            lower = prefix(y - 1)
            agree += lower
            comparable += lower + seen - prefix(y)
        for y in ys:
            while y < len(tree):
                tree[y] += 1
                y += y & -y
        seen += len(ys)
    return {
        "comparable_pairs": comparable,
        "concordant_pairs": agree,
        "agreement_fraction": agree / comparable if comparable else None,
    }


def search(
    grid, run, dest, native, *, scope="top", budget=None, holdout=0, seed=1, workers=1, packet_metadata=None
):
    dest = Path(dest)
    if dest.exists():
        raise ValueError("search output already exists")
    if scope not in ("top", "all") or (scope == "all" and (budget is not None or holdout)):
        raise ValueError("use top with an optional budget, or all without one")
    if budget is not None:
        integer(budget, "packet budget", 1)
    integer(holdout, "packet holdout", 0)
    integer(workers, "packet workers", 1)
    integer(seed, "ns-3 seed", 1)
    run = Path(run)
    artifact = (run / "interconnect.json").read_bytes()
    trace = (run / "trace.json").read_bytes()
    template = ServiceTemplate(json.loads(artifact), json.loads(trace))
    start = perf_counter()
    rows = []
    for ident, f in enumerate(designs(grid.get("base", {}), grid["axes"])):
        row = {"id": ident, "design": asdict(f), "proxy": None, "packet": None}
        try:
            row["proxy"] = template.project({k: estimate(op, f) for k, op in template.operations.items()})
        except Unavailable as exc:
            row["proxy_reason"] = str(exc)
        rows.append(row)
    selected = shortlist(rows, grid["top_fraction"])
    shortlist_set = set(selected)
    heads = selected
    if budget is not None and len(selected) > budget:
        # Preserve the two objective leaders, spread the other slots through the shortlist.
        nfirst = min(2, budget)
        rest = budget - nfirst
        heads = selected[:nfirst] + [
            selected[nfirst + (len(selected) - nfirst) * i // rest] for i in range(rest)
        ]
    outside = [r["id"] for r in rows if r["id"] not in shortlist_set]
    controls = set(random.Random(seed).sample(outside, min(holdout, len(outside))))
    audits = list(range(len(rows))) if scope == "all" else heads + sorted(controls)
    proxy_s = perf_counter() - start
    start = perf_counter()

    def audit(idx):
        row = rows[idx]
        try:
            measurements = {
                k: native(op, Fabric(**row["design"]), seed) for k, op in template.operations.items()
            }
            row["packet"] = template.project({k: m["ns"] for k, m in measurements.items()})
            row["packet_shape_ns"] = {k: m["ns"] for k, m in measurements.items()}
            row["packet_counters"] = {
                k: {
                    name: m.get("counters", {}).get(name)
                    for name in (
                        "fecCorrectable",
                        "fecUncorrectable",
                        "retransmittedPackets",
                        "permanentLosses",
                    )
                }
                for k, m in measurements.items()
            }
        except Unavailable as exc:
            row["packet_reason"] = str(exc)

    if workers == 1:
        for idx in audits:
            audit(idx)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(audit, audits):
                pass
    packet_s = perf_counter() - start
    paired = [r for r in rows if r["packet"] is not None and r["proxy"] is not None]
    finite = [r for r in rows if r["packet"] is not None]
    complete = len(audits) == len(rows)
    best = {}
    regret = {}
    for key in OBJECTIVES:
        lowest = key == "tpot_ns"
        order = (lambda v: v) if lowest else (lambda v: -v)
        ranked = [r for r in rows if r["proxy"] is not None]
        pick = min(ranked, key=lambda r: (order(r["proxy"][key]), r["id"])) if ranked else None
        winner = min(finite, key=lambda r: (order(r["packet"][key]), r["id"])) if finite else None
        best[key] = {
            "proxy_id": pick["id"] if pick else None,
            "packet_audited_id": winner["id"] if winner else None,
        }
        regret[key] = None
        if complete and winner and pick and pick["packet"]:
            optimum = winner["packet"][key]
            regret[key] = 100 * abs(pick["packet"][key] - optimum) / optimum
    result = {
        "schema": 1,
        "method": "locked_synchronous_batch_serial_network",
        "source_commit": REV,
        "template_sha256": sha256(artifact).hexdigest(),
        "trace_sha256": sha256(trace).hexdigest(),
        "candidate_count": len(rows),
        "proxy_unavailable": sum(r["proxy"] is None for r in rows),
        "top_fraction": grid["top_fraction"],
        "shortlist_size": len(selected),
        "packet_scope": scope,
        "packet_budget": budget,
        "packet_attempted": len(audits),
        "packet_workers": workers,
        "packet_metadata": packet_metadata,
        "holdout_requested": holdout,
        "holdout_attempted": len(controls),
        "packet_unavailable": len(audits) - len(finite),
        "paired_count": len(paired),
        "exhaustive_packet_coverage": complete,
        "seed": seed,
        "proxy_wall_s": proxy_s,
        "packet_wall_s": packet_s,
        "best": best,
        "regret_vs_finite_packet_set_pct": regret if complete else None,
        "paired_mape_pct": {
            k: 100 * sum(abs(r["proxy"][k] / r["packet"][k] - 1) for r in paired) / len(paired)
            if paired
            else None
            for k in ("ttft_ns", *OBJECTIVES, "output_tok_s_gpu")
        },
        "ordering": {k: ordering([(r["proxy"][k], r["packet"][k]) for r in paired]) for k in OBJECTIVES},
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    audited = set(audits)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "sweep"
        stage.mkdir()
        with (
            (stage / "candidates.jsonl.gz").open("wb") as stream,
            gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as compressed,
        ):
            for row in rows:
                identifier = row["id"]
                group = "all" if scope == "all" else ("holdout" if identifier in controls else "shortlist")
                row.update(
                    shortlisted=identifier in shortlist_set,
                    packet_attempted=identifier in audited,
                    audit_group=group if identifier in audited else None,
                )
                compressed.write((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode())
        for name, data in (("grid", grid), ("summary", result)):
            (stage / (name + ".json")).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        stage.rename(dest)
    return result
