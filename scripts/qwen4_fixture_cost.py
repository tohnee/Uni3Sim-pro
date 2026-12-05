"""Worker CPU timings for synthetic Qwen4 decisions in isolation, without services."""

import argparse
import json
import platform
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from scripts.measure_collectives import save_new
from tests.qwen4_observe_fixture import prepare_observations

PATHS = ("unobserved", "captured", "serialized")
CASES = [("decode", 9, 1), ("prefill", 0, 9), ("boundary_chunk", 2048, 7)]


def stats(values):
    return {
        "trials": values,
        "median": median(values),
        "min": min(values),
        "max": max(values),
    }


def row(name, before, n, repeats, warm):
    no, yes = prepare_observations(False), prepare_observations(True)

    def serialized(m):
        return json.dumps(yes(m), separators=(",", ":"))

    fns = {"unobserved": no, "captured": yes, "serialized": serialized}
    members = [{"id": "test", "before": before, "scheduled": n}]
    expected = yes(members)
    encoded = serialized(members)
    if expected != json.loads(encoded):
        raise ValueError("payload differs after encoding")
    cnt = sum(len(ids) for field in ("qsa", "moe") for ids in expected[field].values())
    times = {p: [] for p in PATHS}
    for i in range(-warm, repeats):
        k = i % 3
        order = PATHS[k:] + PATHS[:k]
        if i // 3 % 2:
            order = order[::-1]
        for p in order:
            t0 = perf_counter_ns()
            result = fns[p](members)
            t = perf_counter_ns() - t0
            if i >= 0:
                times[p].append(t)
            if (
                result
                != {"unobserved": None, "captured": expected, "serialized": encoded}[p]
            ):
                raise ValueError("worker decisions changed between repetitions")
            del result
    return {
        "name": name,
        "before": before,
        "tokens": n,
        "decision_rows": cnt,
        "serialized_bytes": len(encoded.encode()),
        "timing_ns": {k: stats(v) for k, v in times.items()},
        "paired_overhead_ns": {
            component: stats(
                [x - y for x, y in zip(times[after], times[base], strict=True)]
            )
            for component, after, base in [
                ("capture", "captured", "unobserved"),
                ("json", "serialized", "captured"),
            ]
        },
    }


def run(repeats=24, warm=6):
    if repeats <= 0 or warm <= 0:
        raise ValueError("need warmup and measured repetitions")
    return {
        "source_kind": "cpu_fixture_worker_wall_clock",
        "hardware_run_performed": False,
        "scope": "single worker CPU synthetic decision generation + optional capture and JSON encoding; no IPC or disk I/O",
        "python": platform.python_version(),
        "cpu": platform.machine(),
        "os": platform.system(),
        "repeats": repeats,
        "warmup": warm,
        "cases": [row(*c, repeats, warm) for c in CASES],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    save_new(parser.parse_args().out, run())
