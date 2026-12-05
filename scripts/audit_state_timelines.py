"""Reconstruct state, calendars and work from archived events using only the stdlib."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from math import ceil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "evidence" / "state-timeline"
CASES = ("tp4", "tp8", "tp8-packet", "tp8-boundary", "tp8-host-stress")
RES = ("gpu", "host", "fabric")
FIELDS = ("flops", "hbm_bytes", "host_bytes", "logical_tx_bytes")


def check(cond, message):
    if not cond:
        raise ValueError(message)


def logical(op, world):
    if op is None:
        return 0
    ranks = op["ranks"]
    n = len(ranks)
    b = op["payload_bytes"]
    check(
        type(b) is int
        and b > 0
        and n > 1
        and len(set(ranks)) == n
        and all(0 <= k < world for k in ranks),
        "invalid message ranks or bytes",
    )
    return {
        "all_reduce": 2 * (n - 1) * b,
        "all_gather": n * b * (1 if op["algorithm"] == "nvls" else n - 1),
        "all_to_all": (n - 1) * b,
        "remote_read": b + 64,
        "send_recv": b,
    }[op["kind"]]


def branch(report, mode):
    b = report[mode]
    requests = {r["id"]: r for r in b["trace"]["requests"]}
    chunks = {k: [] for k in requests}
    released = set()
    versions = {}
    ends = {}
    count = Counter(
        batches=0,
        events=0,
        reads=0,
        writes=0,
        messages=0,
        dependencies=0,
        reader_waits=0,
    )
    priced = last_end = 0
    busy_total = Counter(dict.fromkeys(RES, 0))
    critical = Counter(dict.fromkeys((*RES, "launch"), 0))
    totals = Counter()
    messages = Counter()
    rates = report["assumptions"]["per_rank_rates"] | report["assumptions"].get(
        "per_node_rates", {}
    )
    world = report["world_size"]
    launch = ceil(rates["step_launch_ns"])
    for i, step in enumerate(b["steps"]):
        g = step["resource_timeline"]
        origin = step["start_ns"]
        check(
            g["index"] == i and g["origin_ns"] == origin and origin >= last_end,
            "batch origin",
        )
        last_end = step["end_ns"]
        duration = g["duration_ns"]
        check(
            last_end - origin == duration == step["cost_ns"]
            and g["launch_ns"] == launch,
            "batch duration",
        )
        members = {m["id"] for m in step["members"]}
        check(
            len(members) == len(step["members"]) and not (members & released),
            "duplicate or released member",
        )
        for m in step["members"]:
            k = m["id"]
            check(requests[k]["issue_ns"] <= origin, "batch before issue")
            if m["generated"]:
                chunks[k].append([last_end, m["generated"]])
        previous = {}
        readers = {}
        nodes = {}
        work = Counter()
        busy = Counter(dict.fromkeys(RES, 0))
        for e in g["events"]:
            key, res = e["id"], e["resource"]
            deps = set(e["after"])
            check(
                key == f"{i}:{e['name']}"
                and key not in ends
                and res in RES
                and all(d in ends for d in deps),
                "event identity or dependency",
            )
            ready = max([origin + launch] + [ends[d] for d in deps])
            prior = previous.get(res)
            start = max(ready, ends.get(prior, 0))
            dt = e["end_ns"] - e["start_ns"]
            check(
                prior == e["resource_predecessor"]
                and origin + e["ready_ns"] == ready
                and start == origin + e["start_ns"]
                and e["queue_ns"] == start - ready
                and dt >= 0
                and start + dt <= last_end,
                "resource start or end",
            )
            candidates = deps & nodes.keys()
            if prior:
                candidates.add(prior)
            cp = e["critical_predecessor"]
            check(
                (cp in candidates and ends[cp] == start) if candidates else cp is None,
                "critical predecessor",
            )
            previous[res] = key
            ends[key] = start + dt
            nodes[key] = e
            busy[res] += dt
            for mode_ref in ("reads", "writes"):
                touched = set()
                for rid, state, layer, rank, v in e[mode_ref]:
                    s = (rid, state, layer, rank)
                    check(
                        rid in members
                        and rank >= -1
                        and rank < world
                        and v >= 0
                        and s not in touched,
                        "invalid state reference",
                    )
                    touched.add(s)
                    old, writer = versions.get(s, (-1, None))
                    check(
                        writer is None or writer in deps,
                        "state producer missing dependency",
                    )
                    count[mode_ref] += 1
                    if mode_ref == "reads":
                        check(old == v, "stale or missing state version")
                        readers.setdefault(s, set()).add(key)
                    else:
                        check(v > old, "overwritten state version")
                        waiting = readers.pop(s, set()) - {key}
                        check(waiting <= deps, "reader wait missing")
                        count["reader_waits"] += len(waiting)
                        versions[s] = (v, key)
            op = e["operation"]
            check(
                (res == "fabric") == bool(op)
                and e["logical_tx_bytes"] == logical(op, world),
                "message bytes",
            )
            check(
                not (e["host_bytes"] and res != "host")
                and not ((e["flops"] or e["hbm_bytes"]) and res != "gpu"),
                "misplaced work bytes",
            )
            if op:
                count["messages"] += 1
                messages[op["kind"]] += 1
                if report["assumptions"]["messages"]["backend"] == "bandwidth":
                    nsend = (
                        1
                        if op["kind"] in ("remote_read", "send_recv")
                        else len(op["ranks"])
                    )
                    check(
                        dt
                        == ceil(
                            e["logical_tx_bytes"] / (nsend * rates["link_gbytes_s"])
                        ),
                        "message duration",
                    )
            else:
                expected = ceil(
                    max(
                        e["flops"] / (world * rates["compute_tflops"] * 1000),
                        e["hbm_bytes"] / (world * rates["hbm_gbytes_s"]),
                        e["host_bytes"] / rates["host_gbytes_s"],
                    )
                )
                check(dt == expected, "event work duration")
            for field in FIELDS:
                check(type(e[field]) is int and e[field] >= 0, "invalid work bytes")
                work[field] += e[field]
            count["dependencies"] += len(deps)
        check(max(ends[k] for k in nodes) == last_end, "batch end")
        path = g["critical_path"]
        prior = None
        length = launch
        for key in path:
            e = nodes[key]
            check(e["critical_predecessor"] == prior, "critical path link")
            prior = key
            dt = e["end_ns"] - e["start_ns"]
            critical[e["resource"]] += dt
            length += dt
        check(
            length == duration and prior and ends[prior] == last_end,
            "critical path length",
        )
        critical["launch"] += launch
        ledger = step["work"]
        sizes = dict(ledger["bytes_by_op"])
        network = sizes.pop("tp_collective", 0)
        host = sizes.pop("ngram_host", 0) + sizes.pop("engram_host", 0)
        expected = {
            "flops": sum(ledger["flops_by_op"].values()),
            "hbm_bytes": sum(sizes.values()),
            "host_bytes": host,
            "logical_tx_bytes": network,
        }
        check(
            dict(work) == g["totals"] == expected and dict(busy) == g["busy_ns"],
            "ledger bytes or busy mismatch",
        )
        done = {k for k in members if requests[k]["complete_ns"] == last_end}
        check(g["released_requests"] == sorted(done), "release mismatch")
        released.update(done)
        versions = {k: v for k, v in versions.items() if k[0] not in done}
        check(len(versions) == g["live_state_keys"], "live state count")
        count["batches"] += 1
        count["events"] += len(nodes)
        busy_total.update(busy)
        totals.update(work)
        priced += duration
    check(not versions and released == requests.keys(), "undrained state")
    for k, r in requests.items():
        check(
            chunks[k] == r["chunks"] and r["complete_ns"] == chunks[k][-1][0],
            "absolute token timeline",
        )
    expected_summary = {
        "busy_ns": dict(busy_total),
        "critical_ns": dict(critical),
        "totals": dict(totals),
        "messages": dict(messages),
        "priced_ns": priced,
        "event_count": count["events"],
    }
    check(expected_summary == b["resource_summary"], "branch summary")
    return dict(
        count,
        remaining_state_keys=len(versions),
        released_requests=len(released),
        **totals,
    )


def audit(report):
    return {mode: branch(report, mode) for mode in ("fixed", "free")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    files = {}
    total = Counter()
    for case in CASES:
        for model in ("ds41", "qwen4"):
            key = f"{case}/{model}.json.gz"
            archive = (args.root / key).read_bytes()
            result = audit(json.loads(gzip.decompress(archive)))
            for row in result.values():
                total.update(row)
            files[key] = {
                "sha256": hashlib.sha256(archive).hexdigest(),
                "branches": result,
            }
    result = {
        "schema": 1,
        "check": "passed",
        "scope": "Internal event, state, work, critical path and token timeline consistency. Packet prices are not independently rerun. Hardware accuracy is untested.",
        "total": dict(total),
        "archives": files,
    }
    (args.out or args.root / "audit.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(dict(total))


if __name__ == "__main__":
    main()
