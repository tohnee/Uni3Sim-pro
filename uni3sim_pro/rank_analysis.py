"""Reconcile synchronous TP journals, with each device clock kept separate."""

from .metrics import integer


def need(condition, message):
    if not condition:
        raise ValueError(message)


def shape(members):
    seen = set()
    result = []
    for m in members:
        rid = m["id"]
        need(
            isinstance(rid, str) and rid and rid not in seen,
            "invalid or duplicate member",
        )
        seen.add(rid)
        result.append(
            [
                rid,
                integer(m["before"], "before"),
                integer(m["scheduled"], "scheduled", 1),
            ]
        )
    return sorted(result)


def merge(batches, ranks, meta, ids, host_clock, hardware):
    world = meta["world_size"]
    need(world in (4, 8) and set(ranks) == set(range(world)), "incomplete TP ranks")
    need(
        batches and all(len(rows) == len(batches) for rows in ranks.values()),
        "incomplete batch stream",
    )
    need(
        host_clock
        and meta["session_id"]
        and ids
        and all(ids.values())
        and len(ids) == len(set(ids.values())),
        "missing session/clock/unique request IDs",
    )

    def remap(members):
        result = []
        for m in members:
            matches = [
                key
                for key, w in ids.items()
                if m["id"] == w or m["id"].startswith(w + "-")
            ]
            need(len(matches) <= 1, "ambiguous request ID")
            if matches:
                result.append({**m, "id": matches[0]})
        need(
            not result or len(result) == len(members),
            "measured and unmeasured requests mixed",
        )
        shape(result)
        return result

    schedule = []
    workers = []
    prev = 0
    devices = {}
    for i, b in enumerate(batches):

        def validate(row, source, i=i):
            need(
                all(row.get(k) == v for k, v in meta.items()),
                "model, revision, TP or session differs",
            )
            need(
                integer(row["batch_index"], "batch_index") == i
                and row.get("source_kind") == source,
                f"batch {i} source or ordinal differs",
            )

        validate(b, "native_scheduler" if hardware else "synthetic_scheduler")
        need(b["clock_domain"] == host_clock, "scheduler and client clocks differ")
        for field in (
            "schedule_begin_ns",
            "schedule_ns",
            "update_begin_ns",
            "update_end_ns",
        ):
            ts = integer(b[field], field)
            need(ts >= prev, "non-monotonic synchronous scheduler window")
            prev = ts
        expected = shape(b["members"])
        need(expected, "empty batch")
        selected = remap(b["members"])
        rows = []
        for rank in range(world):
            row = ranks[rank][i]
            validate(row, "cuda_events" if hardware else "cpu_fixture")
            need(
                integer(row["rank"], "rank") == rank and row.get("clock_domain"),
                "wrong rank or missing clock",
            )
            d = row.get("device_uuid")
            need(
                isinstance(d, str)
                and d
                and devices.setdefault(rank, d) == d
                and len(set(devices.values())) == len(devices),
                "unstable or duplicated device UUID",
            )
            need(
                shape(row["members"]) == expected,
                f"batch {i} rank {rank} members differ",
            )
            copied = dict(row, members=remap(row["members"]))
            if row.get("runner_members"):
                need(
                    shape(row["runner_members"]) == expected,
                    f"batch {i} rank {rank} runner shape differs",
                )
                copied["runner_members"] = remap(row["runner_members"])
            rows.append(copied)
        if selected:
            schedule.append(dict(b, members=selected))
            workers.append(rows)
    need(schedule, "no measured batches")
    return schedule, workers


COMM = {
    "all_reduce",
    "all_gather",
    "gather",
    "reduce_scatter",
    "all_to_all",
    "broadcast",
    "send_recv",
}


def rank_windows(row):
    from collections import Counter, defaultdict

    changes = defaultdict(list)
    scopes = Counter()
    elapsed = integer(row["duration_ns"], "worker duration")
    for e in row["events"]:
        t = integer(e["start_ns"], "event start")
        u = integer(e["end_ns"], "event end")
        need(t <= u <= elapsed, "event interval outside worker envelope")
        need(e.get("clock_domain") == row["clock_domain"], "mixed device clocks")
        kind = "comm" if e["kind"] in COMM else e["kind"]
        stream = integer(e["stream_id"], "stream")
        scopes[kind] += 1
        changes[t].append((kind, stream, 1))
        changes[u].append((kind, stream, -1))
    active = defaultdict(Counter)
    pre = compute = comm = overlap = distinct = last = 0
    for t in sorted(changes):
        dt = t - last
        p, c, n = active["prefetch"], active["compute"], active["comm"]
        pre += dt * bool(p)
        compute += dt * bool(c)
        comm += dt * bool(n)
        if p and c:
            overlap += dt
            if not n and any(a != b for a in p for b in c):
                distinct += dt
        for kind, s, delta in changes[t]:
            active[kind][s] += delta
            if not active[kind][s]:
                del active[kind][s]
        last = t
    both = scopes["prefetch"] and scopes["compute"]
    return {
        "rank": row["rank"],
        "device_uuid": row["device_uuid"],
        "worker_ns": elapsed,
        "scope_counts": dict(scopes),
        "prefetch_ns": pre if scopes["prefetch"] else None,
        "compute_scope_ns": compute if scopes["compute"] else None,
        "comm_scope_ns": comm if scopes["comm"] else None,
        "scope_overlap_ns": overlap if both else None,
        "distinct_stream_overlap_excluding_comm_ns": distinct if both else None,
        "prefetch_outside_compute_scope_ns": pre - overlap if both else None,
    }


def signature(msg):
    op = msg.get("operation") or msg
    return [
        op["kind"],
        integer(op["payload_bytes"], "per-rank message input", 1),
        list(op.get("ranks") or []),
    ]


def dt(event):
    return event["end_ns"] - event["start_ns"]


def histogram(events, small):
    from collections import defaultdict

    groups = defaultdict(list)
    for e in events:
        kind, size, _ = signature(e)
        groups[kind, size, e.get("backend") or "unknown"].append(dt(e))
    return [
        {
            "kind": k,
            "input_bytes": size,
            "backend": b,
            "small": size <= small,
            "count": len(v),
            "sum_ns": sum(v),
            "min_ns": min(v),
            "max_ns": max(v),
        }
        for (k, size, b), v in sorted(groups.items())
    ]


def difference(a, b):
    from itertools import zip_longest

    for i, (x, y) in enumerate(zip_longest(a, b)):
        if x != y:
            return {"index": i, "left": x, "right": y}
    return None


def compare_messages(rows, events, small):
    expected = [e for e in events if e["operation"]]
    received = [[e for e in row["events"] if e["kind"] in COMM] for row in rows]
    signatures = [list(map(signature, arr)) for arr in received]
    primary = signatures[0]
    mismatch = None
    for r, s in enumerate(signatures):
        d = difference(primary, s)
        if d:
            mismatch = dict(rank=r, **d)
            break
    group = list(range(len(rows)))
    known = not mismatch and bool(primary) and all(x[2] == group for x in primary)
    diff = difference(list(map(signature, expected)), primary)
    pairs = []
    if known and diff is None:
        for i, e in enumerate(expected):
            kind, size, _ = primary[i]
            backends = [msg[i].get("backend") or "unknown" for msg in received]
            times = [dt(msg[i]) for msg in received]
            pairs.append(
                {
                    "index": i,
                    "name": e["name"],
                    "kind": kind,
                    "input_bytes": size,
                    "backend_by_rank": backends,
                    "slowest_rank_ns": max(times),
                    "spread_ns": max(times) - min(times),
                    "predicted_minus_slowest_ns": dt(e) - max(times),
                }
            )
    return {
        "expected_calls": len(expected),
        "group_calls": len(primary) if known else None,
        "small_group_calls": sum(x[1] <= small for x in primary) if known else None,
        "first_rank_mismatch": mismatch,
        "first_reference_mismatch": diff,
        "reference_histogram": histogram(expected, small),
        "per_rank_histograms": [histogram(msg, small) for msg in received],
        "ordinal_pairs": pairs,
    }


def diagnose(batches, workers, fixed, free, issued, origin, small):
    from .calibration import first_shape_difference

    need(
        batches and first_shape_difference(batches, fixed) is None,
        "fixed membership differs from schedule",
    )
    obs = []
    prev = 0
    for i, (b, ranks, f) in enumerate(zip(batches, workers, fixed, strict=True)):
        t0 = b["schedule_begin_ns"] - origin
        t1 = b["update_end_ns"] - origin
        need(t0 >= prev and t1 > t0, "invalid scheduler envelope")
        need(
            all(issued[m["id"]] <= b["schedule_ns"] - origin for m in b["members"]),
            "batch scheduled before client issued request",
        )
        wall = t1 - t0
        price = f["cost_ns"]
        need(
            price == dt(f) == f["resource_timeline"]["duration_ns"],
            "replay cost mismatch",
        )
        events = f["resource_timeline"]["events"]
        windows = [rank_windows(row) for row in ranks]
        longest = max(w["worker_ns"] for w in windows)
        obs.append(
            {
                "index": i,
                "worker_batch_index": b["batch_index"],
                "members": b["members"],
                "observed_start_ns": t0,
                "observed_end_ns": t1,
                "observed_wall_ns": wall,
                "scheduler_ns": b["schedule_ns"] - b["schedule_begin_ns"],
                "dispatch_to_update_ns": b["update_begin_ns"] - b["schedule_ns"],
                "update_ns": b["update_end_ns"] - b["update_begin_ns"],
                "previous_gap_ns": t0 - prev,
                "predicted_ns": price,
                "signed_cost_error_ns": price - wall,
                "relative_error": (price - wall) / wall,
                "start_drift_ns": f["start_ns"] - t0,
                "end_drift_ns": f["end_ns"] - t1,
                "max_worker_duration_ns": longest,
                "predicted_minus_max_worker_ns": price - longest,
                "worker_exceeds_wall": longest > wall,
                "per_rank": windows,
                "messages": compare_messages(ranks, events, small),
            }
        )
        prev = t1
    d = first_shape_difference(batches, free)
    if d:
        i = d["index"]
        t = obs[i]["observed_start_ns"] if i < len(obs) else None
        u = free[i]["start_ns"] if i < len(free) else None
        d.update(
            observed_start_ns=t,
            free_start_ns=u,
            prefix_cost_error_ns=sum(
                s["cost_ns"] - r["observed_wall_ns"]
                for s, r in zip(free[:i], obs[:i], strict=True)
            ),
            prefix_end_drift_ns=free[i - 1]["end_ns"] - obs[i - 1]["observed_end_ns"]
            if i
            else None,
            client_issues_between_boundaries=sorted(
                k for k, v in issued.items() if min(t, u) < v <= max(t, u)
            )
            if t is not None and u is not None
            else None,
        )
    err = [abs(b["signed_cost_error_ns"]) for b in obs]
    return {
        "batches": obs,
        "mae_ns": sum(err) / len(err),
        "wape": sum(err) / sum(b["observed_wall_ns"] for b in obs),
        "worst_absolute_batch_error_index": err.index(max(err)),
        "first_free_divergence": d,
    }


def options(replay):
    a = replay["assumptions"]
    need(a["messages"]["backend"] == "bandwidth", "expected default network baseline")
    out = {
        "budget": a["max_batched_tokens"],
        "cap": a["max_seqs"],
        "resource_timeline": True,
        "rates": {**a["per_rank_rates"], **a.get("per_node_rates", {})},
    }
    for key in (
        "ngram_placement",
        "engram_placement",
        "engram_cache_rows",
        "prefill_policy",
        "state_limit_bytes",
    ):
        if key in a:
            out[key] = a[key]
    return out


def independent(cli, control, observed, budget, comparison):
    w = control["workload"]
    need(
        not any(
            key in w
            for key in ("routes", "engram", "qsa", "steps", "ledger_provenance")
        ),
        "control must be unobserved",
    )
    prediction = cli.simulate(
        w, control["world_size"], fixed=False, client=control, **budget
    )
    paired = comparison["matched_output_ids"]
    ao = {r["id"]: r["at_ns"] for r in observed["workload"]["requests"]}
    return {
        "matched_output_ids": paired,
        "issue_minus_observed_ns": {
            r["id"]: r["at_ns"] - ao[r["id"]] for r in w["requests"]
        },
        "paired_relative_errors": comparison["signed_relative_errors_by_baseline"][
            "control"
        ]
        if paired
        else None,
        "scores": comparison["scores"],
        "free_on_control_arrivals": {
            "first_batch_start_ns": prediction["free"]["steps"][0]["start_ns"],
            "workload_sha256": prediction["workload_sha256"],
            "scores": prediction["free"]["scores"],
            "errors": {
                k: x["free"]
                for k, x in prediction["client_comparison"]["errors"].items()
                if "free" in x
            },
        },
    }


def physical_pair(observed, control, workers):
    def common(args):
        out = []
        it = iter(args)
        for flag in it:
            if flag in ("--worker-cls", "--scheduler-cls", "--port"):
                next(it)
            else:
                out.append(flag)
        return out

    switches = {"--worker-cls", "--scheduler-cls"}
    need(
        observed["rank_capture"] is True
        and control["rank_capture"] is False
        and switches.issubset(observed["serve_argv"])
        and switches.isdisjoint(control["serve_argv"]),
        "invalid server observation flags",
    )
    need(
        common(observed["serve_argv"]) == common(control["serve_argv"])
        and observed.get("serve_env") == control.get("serve_env")
        and observed["vllm_version"] == control["vllm_version"],
        "unpaired engine configuration",
    )
    for key in ("devices", "driver", "torch", "nccl", "cuda"):
        need(
            observed["hardware"].get(key) == control["hardware"].get(key),
            "physical or runtime mismatch",
        )
    devices = observed["hardware"]["devices"]
    need(
        [(x["rank"], x["uuid"]) for x in devices]
        == [(r["rank"], r["device_uuid"]) for r in workers],
        "worker devices differ from checked server devices",
    )


def analyze_session(folder, small_bytes=65536):
    import json
    from pathlib import Path

    from scripts.unified_session import summarize

    from . import ds41_cli, ds41_model, qwen4_cli, qwen4_model
    from .text_replay import digest

    folder = Path(folder)
    integer(small_bytes, "small message threshold", 1)
    obs = folder / "observed"
    ctrl = folder / "control"

    def read(path):
        return json.loads(path.read_text())

    def rows(path):
        with path.open() as f:
            return [json.loads(line) for line in f]

    launch = read(folder / "launch.json")
    run = read(obs / "session.json")
    check = read(ctrl / "session.json")
    target = run["target"]
    hardware = run["hardware_run_performed"]
    need(
        isinstance(hardware, bool) and check["hardware_run_performed"] is hardware,
        "session provenance differs",
    )
    spec = launch["observed"]
    meta = {k: spec[k] for k in ("model", "revision", "world_size")}
    tp = meta["world_size"]
    for session, mode in ((run, "observed"), (check, "control")):
        expected = mode == "observed"
        need(
            session.get("mode") == mode
            and session.get("rank_capture") is expected
            and launch[mode].get("rank_capture") is expected,
            "hook flags differ",
        )
        need(
            all(launch[mode][k] == meta[k] for k in meta)
            and session["model"] == meta["model"]
            and session["world_size"] == tp
            and target == session["target"] == launch[mode]["target"],
            "session configuration differs",
        )
    meta["session_id"] = run["session_id"]
    need(
        not list(ctrl.glob("rank-*.jsonl")) and not list(ctrl.glob("scheduler*.jsonl")),
        "control has observation sidecars",
    )
    need(
        {p.name for p in obs.glob("rank-*.jsonl")}
        == {f"rank-{r}.jsonl" for r in range(tp)},
        "incomplete journal files",
    )
    pair = summarize(folder)
    if (meta["model"], meta["revision"]) == (ds41_model.MODEL, ds41_model.REVISION):
        cli = ds41_cli
    else:
        need(
            (meta["model"], meta["revision"])
            == (qwen4_model.MODEL, qwen4_model.REVISION),
            "unknown model revision",
        )
        cli = qwen4_cli
    client = read(obs / "client.json")
    control = read(ctrl / "client.json")
    scheduler = rows(obs / "scheduler-batches.jsonl")
    ranks = {i: rows(obs / f"rank-{i}.jsonl") for i in range(tp)}
    bs, ws = merge(
        scheduler, ranks, meta, client["engine_ids"], client["clock_domain"], hardware
    )
    if hardware:
        physical_pair(read(obs / "server.json"), read(ctrl / "server.json"), ws[0])
    trace = read(obs / "trace.json")
    rep = read(obs / "replay.json")
    need(
        all(doc.get(k) == v for doc in (trace, rep) for k, v in meta.items()),
        "replay metadata mismatch",
    )
    opts = options(rep)
    rebuilt = cli.simulate(trace, tp, client=client, **opts)
    # Compare serialized structures so tuples and arrays use the same representation.
    need(digest(rebuilt) == digest(rep), "replay differs from recomputed trace")
    del rebuilt
    issued = {r["id"]: r["at_ns"] for r in trace["requests"]}
    origin = client["client_trace"]["window_start_ns"]
    diag = diagnose(
        bs, ws, rep["fixed"]["steps"], rep["free"]["steps"], issued, origin, small_bytes
    )
    from . import admission

    enqueues = admission.join(scheduler, client["engine_ids"], issued, origin)
    return dict(
        **(
            {
                "admission": admission.diagnose(
                    enqueues, bs, cli, trace, rep, opts, origin
                )
            }
            if enqueues
            else {}
        ),
        schema=1,
        **meta,
        target=target,
        hardware_run_performed=hardware,
        source_kind="cuda_events" if hardware else "cpu_fixture",
        control_session=control["session_id"],
        workload_sha256=rep["workload_sha256"],
        schedule_sha256=rep["schedule_sha256"],
        batch_count=len(bs),
        excluded_untracked_batches=len(scheduler) - len(bs),
        small_bytes_inclusive=small_bytes,
        dispatch_profile=dispatch_profile(ws, small_bytes),
        qwen_observations=conditional(cli, trace, ws, opts)
        if cli is qwen4_cli
        else None,
        scopes={
            "duration": "scheduler entry to update return, includes observation overhead",
            "overlap": "interval union intersection per rank, scope concurrency only",
            "dispatch": "rank samples per operation, size and observed API backend",
            "ordinal_pairs": "candidate matches only when kind/input/participants sequences agree",
            "issue_candidates": (
                "client issue times, see admission section for enqueue observations"
                if enqueues
                else "client issue times, server admission timestamps unavailable"
            ),
            "control": "uses independent actual issues, known output IDs and default structural replay",
        },
        diagnosis=diag,
        independent_control=independent(cli, control, client, opts, pair),
    )


def stats(values):
    from statistics import median

    return (
        {"samples": len(values), "median": median(values), "max": max(values)}
        if values
        else None
    )


def dispatch_profile(workers, small):
    from collections import defaultdict

    groups = defaultdict(lambda: ([], [], []))
    for rows in workers:
        for row in rows:
            for e in row["events"]:
                if e["kind"] not in COMM:
                    continue
                kind, size, _ = signature(e)
                outer, inner, gaps = groups[kind, size, e.get("backend") or "unknown"]
                outer.append(dt(e))
                if "core_start_ns" in e or "core_end_ns" in e:
                    a = integer(e.get("core_start_ns"), "core start")
                    b = integer(e.get("core_end_ns"), "core end")
                    need(
                        e["start_ns"] <= a <= b <= e["end_ns"],
                        "core outside collective envelope",
                    )
                    inner.append(b - a)
                    gaps.append(dt(e) - (b - a))
    return [
        {
            "kind": k,
            "input_bytes": size,
            "backend": b,
            "size_class": "small" if size <= small else "large",
            "outer_ns": stats(v),
            "core_ns": stats(w),
            "outside_core_ns": stats(x),
        }
        for (k, size, b), (v, w, x) in sorted(groups.items())
    ]


def conditional(cli, trace, workers, opts):
    from .qwen4_observe import enrich_qwen

    enriched, coverage = enrich_qwen(trace, workers)
    out = {"coverage": coverage, "replay": None}
    if "rank_observation_provenance" in enriched:
        rep = cli.simulate(enriched, trace["world_size"], **opts)
        out["replay"] = {
            "scope": "conditional on the captured per-token decisions in the observed session",
            "provenance": enriched["rank_observation_provenance"],
            "routes_sha256": rep["routes_sha256"],
            "first_shape_difference": rep["first_shape_difference"],
            "fixed_cost_ns": [step["cost_ns"] for step in rep["fixed"]["steps"]],
            "scores": {k: rep[k]["scores"] for k in ("fixed", "free")},
        }
    return out


def main():
    import argparse
    from pathlib import Path

    from scripts.measure_collectives import save_new

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--small-bytes", type=int, default=65536)
    a = parser.parse_args()
    save_new(a.out, analyze_session(a.session, a.small_bytes))


if __name__ == "__main__":
    main()
