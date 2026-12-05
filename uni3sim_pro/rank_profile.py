"""Attribute GPU kernels to worker annotations via CUPTI launch correlation IDs."""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

COMM = re.compile(
    r"nccl|all[_ ]?reduce|all[_ ]?gather|reduce[_ ]?scatter", re.IGNORECASE
)
KINDS = ("prefetch", "compute", "communication", "unassigned")


def times(e):
    a = round(e["ts"] * 1000)
    d = round(e["dur"] * 1000)
    if d < 0:
        raise ValueError("negative Chrome trace duration")
    return a, a + d


def thread(e):
    return (e["pid"], e["tid"])


def categories(e):
    return set(e.get("cat", "").split(","))


def scopes(events):
    spans = defaultdict(list)
    for e in events:
        if e.get("name", "").startswith(
            "uni3.rank."
        ) and "user_annotation" in categories(e):
            spans[thread(e)].append((*times(e), e["name"]))
    launches = defaultdict(set)
    for e in events:
        if not categories(e) & {"cuda_runtime", "cuda_driver"}:
            continue
        corr = e.get("args", {}).get("correlation")
        a, b = times(e)
        inside = [
            (end - start, name)
            for start, end, name in spans[thread(e)]
            if start <= a and b <= end
        ]
        if corr is not None and inside:
            shortest = min(d for d, _ in inside)
            launches[str(corr)].update(name for d, name in inside if d == shortest)
    return launches


def overlap(intervals):
    changes = defaultdict(list)
    for a, b, kind, stream in intervals:
        changes[a].append((kind, stream, 1))
        changes[b].append((kind, stream, -1))
    busy = defaultdict(Counter)
    amounts = Counter()
    prev = min(changes, default=0)
    for at, change in sorted(changes.items()):
        duration = at - prev
        for kind, counts in busy.items():
            if counts:
                amounts[kind] += duration
        lookup, compute = busy["prefetch"], busy["compute"]
        if lookup and compute and len(set(lookup) | set(compute)) > 1:
            amounts["overlap"] += duration
        prev = at
        for kind, stream, sign in change:
            busy[kind][stream] += sign
            if not busy[kind][stream]:
                del busy[kind][stream]
    return amounts


def summarize(trace):
    events = [e for e in trace["traceEvents"] if e.get("ph") == "X"]
    launches = scopes(events)
    counts = dict.fromkeys(KINDS, 0)
    kernels = {k: Counter() for k in KINDS}
    devices = set()
    intervals = []
    for e in events:
        if "kernel" not in categories(e):
            continue
        args = e.get("args", {})
        choices = launches.get(str(args.get("correlation")), set())
        kind = "unassigned"
        if len(choices) == 1:
            label = next(iter(choices)).split(".")[2]
            if label in ("compute", "prefetch"):
                kind = label
            elif label in ("all_reduce", "all_gather", "gather", "reduce_scatter"):
                kind = "communication"
        if COMM.search(e["name"]):
            kind = "communication"
        if args.get("device") is not None:
            devices.add(str(args["device"]))
        if args.get("device") is None or args.get("stream") is None:
            kind = "unassigned"
        counts[kind] += 1
        kernels[kind][e["name"]] += 1
        intervals.append((*times(e), kind, str(args.get("stream"))))
    if len(devices) > 1:
        raise ValueError("profile spans multiple devices")
    totals = overlap(intervals)
    available = bool(counts["prefetch"] and counts["compute"])
    return {
        "schema": 1,
        "status": ("partial" if counts["unassigned"] else "attributed")
        if available
        else "unavailable",
        "scope": "same device, different stream intersection of GPU kernels launched under annotated host lookup and decoder submodule calls. Includes lookup preparation kernels. Only correlated launches are attributed. Excludes identified communication kernels and memcpy activities.",
        "device": next(iter(devices), None),
        "classified_kernels": counts,
        "kernel_names": kernels,
        "prefetch_ns": totals["prefetch"] if counts["prefetch"] else None,
        "compute_ns": totals["compute"] if counts["compute"] else None,
        "kernel_overlap_ns": totals["overlap"] if available else None,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    a = p.parse_args()
    result = summarize(json.loads(a.trace.read_text()))
    print(json.dumps(dict(result, file=a.trace.name), indent=2))


if __name__ == "__main__":
    main()
