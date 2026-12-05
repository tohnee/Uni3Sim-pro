"""Distinguish client issue time from eligibility at the server's waiting queue."""


def simulate_admitted(cli, trace, tp, delays, **options):
    """Schedule at issue + delays[id] while scoring each request at its original issue."""
    if not isinstance(delays, dict):
        raise ValueError("expected per-request admission lag in integer ns")  # noqa: TRY004
    return cli.simulate(trace, tp, admission_lags_ns=delays, **options)


def join(scheduler, ids, issued, origin):
    """Extract admissions after enclosing batch rows have passed rank_analysis.merge."""
    from .metrics import integer

    if not any("admissions" in batch for batch in scheduler):
        return None
    enqueued = {}
    first = {}
    prev = 0
    for b in scheduler:
        if not isinstance(b.get("admissions"), list):
            raise ValueError("partially missing admission journal")  # noqa: TRY004
        for r in b["admissions"]:
            wire = r["id"]
            start = integer(r["enqueue_begin_ns"], "enqueue begin")
            stop = integer(r["admitted_ns"], "enqueue return")
            if wire in enqueued or not prev <= start <= stop <= b["schedule_begin_ns"]:
                raise ValueError("duplicate or nonmonotonic enqueue")
            enqueued[wire] = (start, stop)
            prev = stop
        prev = b["schedule_begin_ns"]
        for member in b["members"]:
            wire = member["id"]
            if wire not in enqueued:
                raise ValueError("member scheduled before recorded admission")
            first.setdefault(wire, (b["batch_index"], prev))
    if enqueued.keys() != first.keys():
        raise ValueError("unscheduled request in admission journal")
    matched = {}
    for wire, (begin, end) in enqueued.items():
        aliases = [k for k, v in ids.items() if wire == v or wire.startswith(v + "-")]
        if not aliases:
            continue
        key = aliases[0]
        if len(aliases) != 1 or key in matched or key not in issued:
            raise ValueError("ambiguous admission identity")
        if begin - origin < issued[key]:
            raise ValueError("server admission precedes client issue")
        index, scheduled = first[wire]
        matched[key] = {
            "id": key,
            "issue_ns": issued[key],
            "enqueue_begin_ns": begin - origin,
            "admitted_ns": end - origin,
            "enqueue_bracket_ns": end - begin,
            "lag_ns": end - origin - issued[key],
            "first_worker_batch_index": index,
            "first_schedule_ns": scheduled - origin,
            "queue_ns": scheduled - end,
        }
    if matched.keys() != issued.keys():
        raise ValueError("missing admission for client request")
    return list(matched.values())


def divergence(observed, free, records, origin):
    from .calibration import first_shape_difference

    diff = first_shape_difference(observed, free)
    if diff:
        i = diff["index"]
        t = observed[i]["schedule_begin_ns"] - origin if i < len(observed) else None
        u = free[i]["start_ns"] if i < len(free) else None
        between = None
        if t is not None and u is not None:
            between = [
                r["id"] for r in records if min(t, u) < r["admitted_ns"] <= max(t, u)
            ]
        diff.update(
            observed_start_ns=t,
            free_start_ns=u,
            admissions_between_boundaries=between,
            prefix_cost_error_ns=sum(
                f["cost_ns"] - (o["update_end_ns"] - o["schedule_begin_ns"])
                for f, o in zip(free[:i], observed[:i], strict=True)
            ),
            prefix_end_drift_ns=free[i - 1]["end_ns"]
            - (observed[i - 1]["update_end_ns"] - origin)
            if i
            else None,
        )
    return diff


def diagnose(records, batches, cli, trace, rep, opts, origin):
    """Condition on observed server admission with unchanged work and rates."""
    lags = {r["id"]: r["lag_ns"] for r in records}
    oracle = simulate_admitted(cli, trace, trace["world_size"], lags, **opts)
    b = batches[0]
    f = rep["fixed"]["steps"][0]
    af = oracle["fixed"]["steps"][0]
    begin = b["schedule_begin_ns"] - origin
    end = b["update_end_ns"] - origin
    first = {
        "worker_batch_index": b["batch_index"],
        "latest_member_issue_ns": f["start_ns"],
        "latest_member_admitted_ns": af["start_ns"],
        "admission_gate_shift_ns": af["start_ns"] - f["start_ns"],
        "post_admission_wait_ns": begin - af["start_ns"],
        "signed_cost_error_ns": f["cost_ns"] - (end - begin),
        "issue_end_drift_ns": f["end_ns"] - end,
        "admitted_end_drift_ns": af["end_ns"] - end,
    }
    return {
        "lag_ns": lags,
        "requests": records,
        "first_batch": first,
        "observed_clock_first_divergence": clock_diff(
            trace["requests"],
            {r["id"]: r["admitted_ns"] for r in records},
            batches,
            origin,
            opts["budget"],
            opts["cap"],
        ),
        "endpoint": "initial _enqueue_waiting_request return, relative to client window start",
        "scope": "conditional on measured admissions in the observed session",
        "issue_replay_first_divergence": divergence(
            batches, rep["free"]["steps"], records, origin
        ),
        "admitted_replay_first_divergence": divergence(
            batches, oracle["free"]["steps"], records, origin
        ),
    }


def clock_diff(requests, accepted, batches, origin, budget, cap):
    """Exercise the policy at observed decision times up to the first difference."""
    import sys
    from collections import deque

    from .calibration import ROOT, first_shape_difference

    root = ROOT / "upstream/uni3sim"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from evaluation.serving.simulation.simulation_execution import ConformanceBackend
    from src.serving.request_gen.request_stream import RequestSpec
    from src.serving.schedule.backend_protocol import BackendConfig

    pending = deque(sorted(requests, key=lambda r: accepted[r["id"]]))
    cfg = BackendConfig("main", "colocated", budget, cap, 1, scheduler_pipeline_depth=1)
    backend = ConformanceBackend(cfg)
    try:
        for i, b in enumerate(batches):
            t = b["schedule_begin_ns"] - origin
            while pending and accepted[pending[0]["id"]] <= t:
                r = pending.popleft()
                backend.add_request(
                    RequestSpec(
                        accepted[r["id"]] / 1e9,
                        r["id"],
                        len(r["prompt_ids"]),
                        len(r["output_ids"]),
                        prompt_token_ids=tuple(r["prompt_ids"]),
                        output_token_ids=tuple(r["output_ids"]),
                    )
                )
            if not backend.has_work():
                raise ValueError("observed decision before any eligible request")
            out = backend.plan_step(t / 1e9)
            members = [
                {
                    "id": m.request_id,
                    "before": m.computed_tokens,
                    "scheduled": m.input_tokens
                    if m.phase == "prefill"
                    else m.output_tokens,
                }
                for m in out.schedule.requests
            ]
            diff = first_shape_difference([b], [{"members": members}])
            if diff:
                return {**diff, "index": i, "observed_start_ns": t}
            backend.complete_step(out, (b["update_end_ns"] - origin) / 1e9)
        if backend.has_work() or pending:
            raise ValueError("observed schedule ended before draining requests")
    finally:
        backend.close()
    return None
