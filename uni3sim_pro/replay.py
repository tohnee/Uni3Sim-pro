"""Reconstruct per-request schedules and emissions from full Uni³Sim artifacts."""

from math import isfinite

from .metrics import validate


def ns(seconds):
    if not isfinite(seconds) or seconds < 0:
        raise ValueError("expected nonnegative finite virtual time")
    return round(seconds * 1_000_000_000)


def extract(result, lengths):
    if result["deployment"] != "colocated":
        raise ValueError("P/D extraction requires an explicit client-visible emitting pool")
    artifact = result["execution_artifact"]
    entries = artifact["schedule_trace"]["entries"]
    times = {s["step_id"]: s for s in entries}
    if len(times) != len(entries):
        raise ValueError("repeated timed step ID")
    requests = {}
    for arrival in result["request_arrivals_s"]:
        key = arrival["request_id"]
        if key in requests or key not in lengths:
            raise ValueError(f"unknown or repeated arrival {key}")
        start = ns(arrival["arrival_time_s"])
        requests[key] = {"id": key, "scheduled_ns": start, "issue_ns": start,
                         "input_tokens": lengths[key][0], "chunks": [], "steps": [], "status": "ok"}
    if requests.keys() != lengths.keys() or requests.keys() != result["metrics"]["requests"].keys():
        raise ValueError("length contract, arrivals and completed cohort differ")
    for record in artifact["steps"]:
        backend = record["backend_step"]
        sched = backend["schedule"]
        identity = sched["step_id"]
        time = times.pop(identity, None)
        if time is None or time["pool_name"] != sched["pool_name"]:
            raise ValueError(f"{identity}: missing or conflicting timed step")
        start, end = ns(time["start_time_s"]), ns(time["end_time_s"])
        if end < start:
            raise ValueError(f"{identity}: negative duration")
        emitted = backend["generated_tokens"]
        scheduled_ids = {s["request_id"] for s in sched["requests"]}
        if not set(emitted).issubset(scheduled_ids):
            raise ValueError(f"{identity}: unknown emitter")
        for unit in sched["requests"]:
            key = unit["request_id"]
            if key not in requests:
                raise ValueError(f"{identity}: unknown scheduled request {key}")
            r = requests[key]
            if start < r["issue_ns"]:
                raise ValueError(f"{identity}: scheduled before arrival of {key}")
            count = emitted.get(key, 0)
            if type(count) is not int or count < 0:
                raise ValueError(f"{identity}: invalid generated count")
            r["steps"].append({"step_id": identity, "phase": unit["phase"],
                               "start_ns": start, "end_ns": end, "before_tokens": unit["computed_tokens"],
                               "scheduled_input_tokens": unit["input_tokens"], "generated_tokens": count})
            if count:
                r["chunks"].append([end, count])
    if times or not requests:
        raise ValueError("orphan timing records or empty cohort")
    for key, r in requests.items():
        metrics = result["metrics"]["requests"][key]
        r["complete_ns"] = r["issue_ns"] + ns(metrics["latency_s"])
        if sum(n for _, n in r["chunks"]) != lengths[key][1]:
            raise ValueError(f"{key}: generated tokens disagree with workload")
        if r["chunks"]:
            first = r["chunks"][0][0] - r["issue_ns"]
            if abs(first - ns(metrics["ttft_s"])) > 1:
                raise ValueError(f"{key}: first output disagrees with upstream")
            # One ns can be lost when adding independently rounded durations.
            last = r["chunks"][-1][0]
            if last > r["complete_ns"] + 1:
                raise ValueError(f"{key}: output follows recorded completion")
            r["complete_ns"] = max(r["complete_ns"], last)
    pools = result["deployment_plan"]["worker_pools"]
    cards = sum(len(p["ranks"]) for p in pools)
    data = {"schema": 1, "endpoint": "virtual_engine_zero_delivery",
            "backend": result["backend"], "timing_status": result["performance_timing_status"],
            "source_artifact": artifact.get("artifact_sha256"), "window_start_ns": 0,
            "window_end_ns": max(r["complete_ns"] for r in requests.values()),
            "allocated_gpus": cards, "output_denominator_gpus": cards,
            "final_query_id": max(reversed(requests), key=lambda k: requests[k]["scheduled_ns"]),
            "requests": list(requests.values())}
    validate(data)
    return data
