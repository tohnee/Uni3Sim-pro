"""Reconcile the original synthetic TP8 throughput/TPOT example at request level."""

import argparse
import json
from pathlib import Path

from scripts.measure_collectives import save_new

from .metrics import quantile


def branch_report(branch):
    score = branch["scores"]["inferencex"]
    steps = branch["steps"]
    for step in steps:
        if step["end_ns"] - step["start_ns"] != step["target_ns"] + step["draft_ns"]:
            raise ValueError("step clock and serial stage costs differ")
    requests = {}
    values = []
    for rid, events in branch["events"].items():
        commits = [e for e in events if e["committed_ids"]]
        first, last = commits[0]["commit_ns"], commits[-1]["commit_ns"]
        middle = steps[commits[0]["step_index"] + 1 : commits[-1]["step_index"] + 1]
        target = sum(s["target_ns"] for s in middle)
        draft = sum(s["draft_ns"] for s in middle)
        idle = last - first - target - draft
        if idle < 0:
            raise ValueError("overlapping stages in synthetic serial replay")
        n = sum(len(e["committed_ids"]) for e in commits)
        tpot = (last - first) / (n - 1) if n > 1 else None
        if tpot is not None:
            values.append(tpot)
        requests[rid] = {
            "first_ns": first,
            "last_ns": last,
            "last_minus_first_ns": last - first,
            "span_components_ns": {"target": target, "draft": draft, "idle": idle},
            "committed_tokens": n,
            "burst_sizes": [len(e["committed_ids"]) for e in commits],
            "tpot_ns": tpot,
        }
    return {
        "window_ns": score["duration_ns"],
        "output_tokens": score["output_tokens"],
        "output_tok_s": score["output_tok_s"],
        "p90_tpot_ns": quantile(values, 0.9, True),
        "requests": requests,
    }


def explain(data):
    if (
        data["hardware_run_performed"]
        or data["timing_source"] != "uncalibrated_analytical_scenario"
    ):
        raise ValueError("this accounting only applies to the serial analytic clock")
    return {
        mode: {arm: branch_report(data[arm][mode]) for arm in ("off", "on")}
        for mode in ("fixed", "free")
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    save_new(a.out, explain(json.loads(a.replay.read_text())))


if __name__ == "__main__":
    main()
