"""Attribute a difference between two native service runs with matching scheduled work."""

import json
from collections import Counter
from pathlib import Path


def compare(run, reference):
    def load(path):
        p = Path(path)
        read = lambda name: json.loads((p / (name + ".json")).read_text())
        return read("run"), read("interconnect"), read("scores")["inferencex"], read("trace")

    ma, a, sa, ta = load(run)
    mb, b, sb, tb = load(reference)
    if ma["workload_sha256"] != mb["workload_sha256"] or ta["allocated_gpus"] != tb["allocated_gpus"]:
        raise ValueError("attribution requires the same workload and GPU allocation")

    def schedule(trace):
        return [
            (
                q["id"],
                q["issue_ns"],
                [
                    (t["step_id"], t["phase"], t["scheduled_input_tokens"], t["generated_tokens"])
                    for t in q["steps"]
                ],
            )
            for q in trace["requests"]
        ]

    if schedule(ta) != schedule(tb):
        raise ValueError("schedules diverged; exact paired attribution requires matching batches")
    prices_a = {x["shape_id"]: x["ns"] for x in a["shapes"]}
    prices_b = {x["shape_id"]: x["ns"] for x in b["shapes"]}
    steps = []
    for left, right in zip(a["steps"], b["steps"], strict=True):

        def calls(s):
            return [(c["id"], c["shape_id"], c["resources"]) for c in s["calls"]]

        if left["id"] != right["id"] or calls(left) != calls(right):
            raise ValueError("communication calls diverged")
        counts = Counter(c["shape_id"] for c in left["calls"])
        shapes = {
            k: {
                "count": n,
                "per_call_delta_ns": prices_a[k] - prices_b[k],
                "contribution_ns": n * (prices_a[k] - prices_b[k]),
            }
            for k, n in counts.items()
        }
        step_delta = left["duration_ns"] - right["duration_ns"]
        network_delta = left["network_ns"] - right["network_ns"]
        steps.append(
            {
                "id": left["id"],
                "step_delta_ns": step_delta,
                "network_delta_ns": network_delta,
                "residual_delta_ns": step_delta - network_delta,
                "shapes": shapes,
                "shape_rounding_ns": network_delta - sum(v["contribution_ns"] for v in shapes.values()),
            }
        )
    metrics = {}
    for name, key in (
        ("ttft_ns", "p90_ttft_ns"),
        ("tpot_ns", "p90_tpot_ns"),
        ("output_tok_s_gpu", "output_tok_s_per_allocated_gpu"),
    ):
        metrics[name] = {
            "candidate": sa[key],
            "reference": sb[key],
            "signed_pct": 100 * (sa[key] / sb[key] - 1),
        }
    return {
        "schema": 1,
        "candidate": a["backend"],
        "reference": b["backend"],
        "metrics": metrics,
        "steps": steps,
        "workload_sha256": ma["workload_sha256"],
        "hardware_measured_locally": False,
    }
