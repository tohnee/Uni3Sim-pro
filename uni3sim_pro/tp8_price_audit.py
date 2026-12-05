"""Explain which TP8 AR/AG training prices survive the original matching policy."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from .metrics import integer
from .rank_analysis import COMM, need
from .tp8_fit import ALL, message_fit, message_key

KINDS = ("all_reduce", "all_gather")
STAGES = (
    "expected_calls",
    "size_present_on_all_ranks",
    "full_group_on_all_ranks",
    "equal_count",
    "known_consistent_backend",
    "positive_duration",
    "usable_group_samples",
)


def _full(event):
    return tuple(event.get("ranks") or ()) == ALL


def _row(k, n, small):
    return {
        "kind": k,
        "input_bytes": n,
        "small": n <= small,
        "funnel": dict.fromkeys(STAGES, 0),
        "expected_example_names": [],
        "reference_call_sites": {},
        "observed_backend_rank_samples": {},
        "observed_examples": [],
        "unpredicted_batches": 0,
        "unpredicted_rank_calls": [0] * 8,
        "full_group_rank_calls": [0] * 8,
        "partial_group_rank_calls": [0] * 8,
        "excluded_calls": Counter(),
        "first_by_reason": {},
        "price_ns": None,
        "usable_group_samples": 0,
    }


def _sum(groups):
    funnel = dict.fromkeys(STAGES, 0)
    rejected = Counter()
    for g in groups:
        for name in funnel:
            funnel[name] += g["funnel"][name]
        rejected.update(g["excluded_calls"])
    return {
        "expected_calls": funnel["expected_calls"],
        "funnel": funnel,
        "excluded_calls": dict(rejected),
        "usable_group_samples": sum(g["usable_group_samples"] for g in groups),
    }


def _count_first(row, reason, n, details):
    row["excluded_calls"][reason] += n
    row["first_by_reason"].setdefault(reason, details)


def _index(graph, workers, other):
    predictions = defaultdict(list)
    for e in graph:
        op = e["operation"]
        if op and op["kind"] in KINDS and _full(op):
            predictions[message_key(op)].append(e)
    raw = defaultdict(lambda: [[] for _ in ALL])
    sizes = defaultdict(set)
    for i, worker in enumerate(workers):
        for e in worker["events"]:
            kind = e["kind"]
            if kind in KINDS:
                raw[message_key(e)][i].append(e)
                sizes[kind].add(e["payload_bytes"])
            elif kind in COMM:
                other[kind][i] += 1
    return predictions, raw, sizes


def _batch(row, bid, native, expect, slots, sizes, vs):
    full = [[e for e in s if _full(e)] for s in slots]
    counts = [len(r) for r in full]
    for i, count in enumerate(counts):
        for msg in slots[i]:
            hist = row["observed_backend_rank_samples"]
            backend = msg.get("backend") or "unknown"
            hist[backend] = hist.get(backend, 0) + 1
            examples = row["observed_examples"]
            if len(examples) < 4:
                desc = {
                    k: msg[k]
                    for k in (
                        "layer",
                        "api",
                        "backend",
                        "backend_api",
                        "group",
                        "input_shape",
                        "dtype",
                        "output_bytes",
                        "dim",
                    )
                    if k in msg
                }
                if desc not in examples:
                    examples.append(desc)
        row["full_group_rank_calls"][i] += count
        row["partial_group_rank_calls"][i] += len(slots[i]) - count
    h = row["funnel"]
    n = len(expect)
    if not n:
        row["unpredicted_batches"] += 1
        for i, slot in enumerate(slots):
            row["unpredicted_rank_calls"][i] += len(slot)
        return
    example = row["expected_example_names"]
    for e in expect:
        name = e.get("name")
        sites = row["reference_call_sites"]
        site = re.sub(r"^L\d+\.", "L*.", name or "unnamed")
        sites[site] = sites.get(site, 0) + 1
        if name and name not in example and len(example) < 4:
            example.append(name)
    context = {
        "batch_index": bid,
        "worker_batch_index": native,
        "predicted_count": n,
        "observed_counts": [len(r) for r in slots],
        "full_group_counts": counts,
        "observed_sizes_same_kind": sorted(sizes),
    }
    h["expected_calls"] += n
    if not any(slots):
        _count_first(row, "size_absent" if sizes else "operation_absent", n, context)
        return
    if not all(slots):
        _count_first(row, "rank_absent", n, context)
        return
    h["size_present_on_all_ranks"] += n
    if not all(full):
        _count_first(row, "participant_mismatch", n, context)
        return
    h["full_group_on_all_ranks"] += n
    if any(c != n for c in counts):
        _count_first(row, "count_mismatch", n, context)
        return
    h["equal_count"] += n
    for index, devices in enumerate(zip(*full, strict=True)):
        backends = [e.get("backend") for e in devices]
        ctx = dict(context, size_ordinal=index, backends=backends)
        if any(b in ("unknown", "", None) for b in backends):
            _count_first(row, "unknown_backend", 1, ctx)
            continue
        if len(set(backends)) != 1:
            _count_first(row, "backend_differs_by_rank", 1, ctx)
            continue
        h["known_consistent_backend"] += 1
        duration = max(e["end_ns"] - e["start_ns"] for e in devices)
        if duration <= 0:
            _count_first(
                row, "nonpositive_duration", 1, dict(ctx, group_max_ns=duration)
            )
            continue
        h["positive_duration"] += 1
        vs.append((duration, backends[0], ctx))


def _finish(row, samples):
    if samples:
        context = samples[0][-1]
        backends = sorted({b for _, b, _ in samples})
        if len(backends) > 1:
            _count_first(
                row,
                "backend_varies_for_size",
                len(samples),
                dict(context, backends_seen=backends),
            )
        elif row["excluded_calls"]:
            _count_first(
                row,
                "size_invalidated",
                len(samples),
                dict(context, causes=sorted(row["excluded_calls"])),
            )
        else:
            row["price_ns"] = ceil(median(t for t, _, _ in samples))
            row["backend"] = backends[0]
            row["usable_group_samples"] = len(samples)
            row["funnel"]["usable_group_samples"] = len(samples)
    row["excluded_calls"] = dict(row["excluded_calls"])
    need(
        sum(row["excluded_calls"].values()) + row["usable_group_samples"]
        == row["funnel"]["expected_calls"],
        "audit does not account for all expected messages",
    )


def audit_prices(graphs, rank_records, small_bytes=65536):
    """Inputs are measured fixed graphs and aligned rank records in rank order."""
    integer(small_bytes, "small message threshold", 1)
    graphs = list(graphs)
    rank_records = list(rank_records)
    rows = {}
    samples = defaultdict(list)
    other = defaultdict(lambda: [0] * 8)
    for i, (events, workers) in enumerate(zip(graphs, rank_records, strict=True)):
        need(
            len(workers) == 8
            and all(w.get("rank", r) == r for r, w in enumerate(workers)),
            "invalid TP8 rank order",
        )
        pred, raw, sizes = _index(events, workers, other)
        for key in sorted(set(pred) | set(raw)):
            if key not in rows:
                rows[key] = _row(*key, small_bytes)
            _batch(
                rows[key],
                i,
                workers[0].get("batch_index"),
                pred[key],
                raw[key],
                sizes[key[0]],
                samples[key],
            )
    for key, row in rows.items():
        _finish(row, samples[key])
    buckets = sorted(rows.values(), key=lambda x: (x["kind"], x["input_bytes"]))

    def select(entries):
        return {
            "total": _sum(entries),
            "small": _sum([x for x in entries if x["small"]]),
        }

    spec, info = message_fit(graphs, rank_records)
    prices = [
        {"kind": b["kind"], "input_bytes": b["input_bytes"], "ns": b["price_ns"]}
        for b in buckets
        if b["usable_group_samples"]
    ]
    coverage = [
        {
            "kind": b["kind"],
            "input_bytes": b["input_bytes"],
            "backend": b["backend"],
            "samples": b["usable_group_samples"],
        }
        for b in buckets
        if b["usable_group_samples"]
    ]
    total = select(buckets)
    need(
        prices == spec["prices"]
        and coverage == info["coverage"]
        and all(
            total["total"][k] == info[k]
            for k in ("expected_calls", "usable_group_samples")
        ),
        "price audit disagrees with actual fitter",
    )
    return dict(
        schema=1,
        prices=prices,
        small_bytes_inclusive=small_bytes,
        by_size=buckets,
        by_kind={k: select([x for x in buckets if x["kind"] == k]) for k in KINDS},
        other_observed_collectives=dict(other),
        **total,
    )


def _case(load, small):
    from .rank_analysis import merge, shape
    from .text_replay import digest

    def read(name):
        return json.loads(load(name))

    def lines(name):
        return [json.loads(line) for line in load(name).splitlines()]

    launch = read("launch.json")
    run = read("observed/session.json")
    hw = run["hardware_run_performed"]
    meta = {k: launch["observed"][k] for k in ("model", "revision", "world_size")}
    meta["session_id"] = run["session_id"]
    need(
        meta["world_size"] == 8 and run["rank_capture"] is True and type(hw) is bool,
        "expected full TP8 observation",
    )
    c = read("observed/client.json")
    pred = read("observed/replay.json")
    trace = read("observed/trace.json")
    need(
        run["session_id"] == c["session_id"]
        and all(t.get(k) == v for k, v in meta.items() for t in (trace, pred)),
        "wrong session/model",
    )
    need(
        digest(trace["requests"])
        == digest(c["workload"]["requests"])
        == pred["workload_sha256"]
        and digest(trace["steps"]) == pred["schedule_sha256"]
        and digest(read("observed/plan.json")) == launch["plan_sha256"],
        "stale input or prediction",
    )
    journal = lines("observed/scheduler-batches.jsonl")
    logs = {i: lines(f"observed/rank-{i}.jsonl") for i in ALL}
    batches, workers = merge(
        journal, logs, meta, c["engine_ids"], c["clock_domain"], hw
    )
    steps = pred["fixed"]["steps"]
    for b, s, t in zip(batches, steps, trace["steps"], strict=True):
        need(
            shape(b["members"]) == shape(s["members"]) == shape(t["members"]),
            "mismatched fixed batch",
        )
    result = audit_prices(
        [s["resource_timeline"]["events"] for s in steps], workers, small
    )
    return dict(
        **meta,
        **result,
        target=run["target"],
        hardware_run_performed=hw,
        disable_custom_all_reduce=launch.get("disable_custom_all_reduce", False),
        plan_sha256=launch["plan_sha256"],
        workload_sha256=pred["workload_sha256"],
        schedule_sha256=pred["schedule_sha256"],
        batch_count=len(steps),
        excluded_batches=len(journal) - len(steps),
    )


def audit_session(folder, small_bytes=65536):
    """Reconcile a full TP8 session against its saved fixed graph."""
    return _case(lambda name: (Path(folder) / name).read_bytes(), small_bytes)


def archive(root, small_bytes=65536):
    """Audit all four training arms in the previous calibration release."""
    from .text_replay import digest

    out = {}
    for family in ("ds41", "qwen4"):
        src = Path(root) / family
        raw = src / "raw.zip"
        with raw.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        need(
            (src / "raw.zip.sha256").read_text().split()[0] == sha,
            "raw archive checksum mismatch",
        )
        out[family] = {}
        with ZipFile(raw) as z:
            for arm in ("allowed", "disabled"):
                case = _case(
                    lambda name, prefix=f"{family}/train-{arm}/": z.read(prefix + name),
                    small_bytes,
                )
                model = json.loads(z.read(f"{family}/fit-{arm}.json"))
                checksum = model.pop("sha256")
                need(digest(model) == checksum, "fit checksum mismatch")
                need(
                    case["session_id"] == model["training"]["observed_session"]
                    and case["disable_custom_all_reduce"] is (arm == "disabled"),
                    "fit identity mismatch",
                )
                fit_msg = model["fit"]["messages"]
                need(
                    case["prices"] == model["parameters"]["message_model"]["prices"]
                    and all(
                        case["total"][k] == fit_msg[k]
                        for k in ("expected_calls", "usable_group_samples")
                    ),
                    "frozen fitter disagrees",
                )
                out[family][arm] = dict(
                    **case,
                    raw_zip_sha256=sha,
                    fit_sha256=checksum,
                    frozen_price_check="equal",
                )
    return out


def main():
    import argparse

    from scripts.measure_collectives import save_new

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("archive", "session"))
    p.add_argument("folder", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--small-bytes", type=int, default=65536)
    a = p.parse_args()
    result = (archive if a.mode == "archive" else audit_session)(
        a.folder, a.small_bytes
    )
    save_new(a.out, result)


if __name__ == "__main__":
    main()
