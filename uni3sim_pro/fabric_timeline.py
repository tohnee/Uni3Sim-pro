"""Run dependent memory, transfer and compute work on named physical resources."""

from collections import defaultdict
from heapq import heappop, heappush

from .fabric import Operation
from .metrics import integer
from .storage import Device, catalog


def timeline(scenario, price):
    resources = scenario["resources"]
    profiles = catalog()
    devices = {}
    for name, spec in resources.items():
        if spec["kind"] == "memory":
            devices[name] = Device(profiles[spec["medium"]])
        elif spec["kind"] not in ("compute", "fabric"):
            raise ValueError("unknown resource kind")
    nodes = scenario["nodes"]
    ids = {n["id"]: i for i, n in enumerate(nodes)}
    if not nodes or len(ids) != len(nodes):
        raise ValueError("empty or repeated event IDs")
    pending = []
    count = {}
    children = defaultdict(list)
    release = {}
    for i, n in enumerate(nodes):
        key = n["id"]
        after = n.get("after", [])
        if n["resource"] not in resources or len(set(after)) != len(after) or not set(after) <= ids.keys():
            raise ValueError("unknown resource/dependency or duplicated dependency")
        count[key] = len(after)
        release[key] = n.get("at_ns", 0)
        integer(release[key], "release time", 0)
        for dep in after:
            children[dep].append(key)
        if not after:
            heappush(pending, (release[key], i))
    free = defaultdict(int)
    events = []
    total = 0
    while pending:
        ready, i = heappop(pending)
        node = nodes[i]
        name = node["resource"]
        kind = resources[name]["kind"]
        info = {}
        begin = ready if kind == "memory" else max(ready, free[name])
        if kind == "memory":
            info = devices[name].access(node["op"], node["addr"], node["bytes"], ready)
            end = info["end_ns"]
        elif kind == "compute":
            integer(node["duration_ns"], "compute duration")  # zero for state publication
            end = begin + node["duration_ns"]
        else:
            op = Operation(**node["op"])
            duration = price(op)
            end = begin + duration
            info = {"native_bytes": op.native_bytes, "logical_tx_bytes": op.logical_tx_bytes}
            total += op.logical_tx_bytes
        free[name] = max(free[name], end)
        events.append(
            {
                "id": node["id"],
                "resource": name,
                "kind": kind,
                "ready_ns": ready,
                "start_ns": begin,
                "end_ns": end,
                "queue_ns": begin - ready,
                "details": info,
            }
        )
        for key in children[node["id"]]:
            release[key] = max(release[key], end)
            count[key] -= 1
            if count[key] == 0:
                heappush(pending, (release[key], ids[key]))
    if len(events) != len(nodes):
        raise ValueError("cycle in dependency graph")
    return {
        "schema": 1,
        "events": events,
        "end_ns": max(free.values()),
        "logical_network_bytes": total,
        "reservation": "one nonpreemptive operation per named fabric; memory maintains internal bank calendars",
    }
