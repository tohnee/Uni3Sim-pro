"""Reprice an observed serial schedule while freezing batch membership."""

from copy import deepcopy
from itertools import zip_longest

from .metrics import integer, validate


def batches(trace):
    table = {}
    for request in trace["requests"]:
        for s in request["steps"]:
            key = s["step_id"]
            group = table.setdefault(key, {"id": key, "start": s["start_ns"], "end": s["end_ns"], "members": []})
            if (s["start_ns"],s["end_ns"]) != (group["start"],group["end"]):
                raise ValueError(f"{key}: inconsistent times across requests")
            group["members"].append((request["id"],s["phase"],s["generated_tokens"]))
    return sorted(table.values(), key=lambda s: (s["start"],s["end"],s["id"]))


def reprice(trace, costs, *, preserve_idle=True):
    validate(trace)
    if trace["endpoint"] != "virtual_engine_zero_delivery":
        raise ValueError("fixed schedule replay requires virtual response events")
    result = deepcopy(trace)
    rows = {r["id"]:r for r in result["requests"]}
    steps = batches(trace)
    if set(costs) - {s["id"] for s in steps}:
        raise ValueError("cost override refers to unknown step")
    old_end = new_end = trace["window_start_ns"]
    times = {}
    for s in steps:
        arrival = max(rows[key]["issue_ns"] for key,_,_ in s["members"])
        slack = s["start"] - max(old_end, arrival)
        if slack < 0 or s["end"] < s["start"]:
            raise ValueError("overlapping steps or step before arrival")
        cost = integer(costs.get(s["id"],s["end"]-s["start"]), "step duration")
        begin = max(new_end, arrival) + (slack if preserve_idle else 0)
        old_end, new_end = s["end"], begin + cost
        times[s["id"]] = (begin, new_end)
    for r in rows.values():
        last = max((s["end_ns"] for s in r["steps"]),default=r["issue_ns"])
        post = r["complete_ns"] - last
        if post < 0:
            raise ValueError("completion before final step")
        r["chunks"] = []
        for s in r["steps"]:
            s["start_ns"], s["end_ns"] = times[s["step_id"]]
            if s["generated_tokens"]:
                r["chunks"].append([s["end_ns"],s["generated_tokens"]])
        r["complete_ns"] = max((s["end_ns"] for s in r["steps"]),default=r["issue_ns"]) + post
    old_done = max(r["complete_ns"] for r in trace["requests"])
    result["window_end_ns"] = max(r["complete_ns"] for r in rows.values()) + trace["window_end_ns"] - old_done
    result["replay_mode"] = "batch_membership_locked"
    validate(result)
    return result


def first_difference(left,right):
    batch = timing = None
    for i,(a,b) in enumerate(zip_longest(batches(left),batches(right))):
        if batch is None and (not a or not b or sorted(a["members"]) != sorted(b["members"])):
            batch = {"index":i,"left":a,"right":b}
        if timing is None and (not a or not b or (a["start"],a["end"]) != (b["start"],b["end"])):
            timing = {"index":i,"left":a,"right":b}
    return {"first_batch_difference":batch,"first_timing_difference":timing}
