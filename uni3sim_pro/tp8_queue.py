"""Observe the scheduler's input queues at a native synchronous scheduling boundary."""

QUEUES = ("running", "waiting", "kv_holding_waiting", "async_kv_waiting")


def _name(obj):
    return str(getattr(obj, "name", obj))


def _request(r):
    return {
        "id": r.request_id,
        "before": getattr(r, "num_computed_tokens", None),
        "tokens": getattr(r, "num_tokens", None),
        "priority": getattr(r, "priority", None),
        "status": _name(getattr(r, "status", "unknown")),
    }


def snapshot(s):
    if not hasattr(s, "running") or (
        s.running and not getattr(s, "_rank_admissions", None)
    ):
        return None
    queues = {key: [_request(item) for item in getattr(s, key)] for key in QUEUES}
    count = sum(map(len, queues.values()))
    if not count:
        return None
    config = s.scheduler_config
    threshold = (
        config.long_prefill_token_threshold
        if config.enable_chunked_prefill and count > 1
        else 0
    )
    if threshold and getattr(s, "adaptive_long_prefill_threshold", False):
        threshold = max(threshold, config.max_num_batched_tokens // count)
    return {
        **queues,
        "deferred_ids": sorted(r.request_id for r in s.deferred_waiting),
        "policy": _name(s.policy),
        "mamba_alignment_enabled": getattr(s, "need_mamba_block_aligned_split", None),
        "native_step_before": getattr(s, "current_step", None),
        "scheduled_limit": s.max_num_scheduled_tokens,
        "input_limit": config.max_num_batched_tokens,
        "active_cap": s.max_num_active_reqs,
        "runner_cap": s.max_num_running_reqs,
        "chunked_prefill": config.enable_chunked_prefill,
        "effective_prefill_threshold": threshold,
        "pause": _name(getattr(s, "_pause_state", "UNPAUSED")),
        "pipeline_cap": getattr(s, "pp_microbatch_cap", None) is not None,
    }


def _conformance(waiting, requests, budget, cap):
    import sys

    from .calibration import ROOT

    root = ROOT / "upstream/uni3sim"
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from evaluation.serving.simulation.simulation_execution import ConformanceBackend
    from src.serving.request_gen.request_stream import RequestSpec
    from src.serving.schedule.backend_protocol import BackendConfig

    backend = ConformanceBackend(
        BackendConfig("main", "colocated", budget, cap, 1, scheduler_pipeline_depth=1)
    )
    try:
        for item in waiting:
            req = requests[item["id"]]
            backend.add_request(
                RequestSpec(
                    0.0,
                    req["id"],
                    len(req["prompt_ids"]),
                    len(req["output_ids"]),
                    prompt_token_ids=tuple(req["prompt_ids"]),
                    output_token_ids=tuple(req["output_ids"]),
                )
            )
        out = backend.plan_step(0.0)
        return [
            [m.request_id, m.computed_tokens, m.input_tokens]
            for m in out.schedule.requests
        ]
    finally:
        backend.close()


def _visible_limits(waiting, budget, cap, threshold, chunked):
    out = []
    for r in waiting[:cap]:
        n = r["tokens"]
        if budget <= 0 or (not chunked and n > budget):
            break
        size = min(n, budget, threshold or budget)
        out.append([r["id"], 0, size])
        budget -= size
    return out


def diagnose(batch, ids, trace, opts, origin):
    """Test first-step selection given the actual initial queue in the raw scheduler row.

    The result compares *shapes* by sorted ID, position and count. Queue and
    selected order remain in the returned records. Caller joins and validates
    session, monotonic clock, wire identities and admission times first.
    """
    from .metrics import integer
    from .rank_analysis import need

    q = batch.get("decision_queue")
    if q is None:
        return {"status": "unknown", "reason": "queue_not_captured"}
    t = integer(q["snapshot_end_ns"], "snapshot time")
    a = batch["schedule_begin_ns"]
    need(
        origin <= a <= t <= batch["schedule_ns"],
        "snapshot outside measured scheduling interval",
    )
    requests = {r["id"]: r for r in trace["requests"]}
    budget = min(
        integer(q["scheduled_limit"], "scheduled limit", 1),
        integer(q["input_limit"], "input limit", 1),
    )
    cap = min(
        integer(q["runner_cap"], "runner cap", 1),
        integer(q["active_cap"], "active cap", 1),
    )
    size = integer(q["effective_prefill_threshold"], "long prefill cap")
    used = sum(integer(m["scheduled"], "scheduled tokens", 1) for m in batch["members"])
    need(
        used <= budget
        and used == q["used"]
        and q["scheduled_limit"] - used == q["scheduled_left"]
        and q["input_limit"] - used == q["input_left"],
        "inconsistent token accounting",
    )
    need(0 < len(batch["members"]) <= cap, "unexpected number of active sequences")
    need(not size or q["chunked_prefill"], "invalid chunk threshold")
    foreign = []

    def remap(w):
        matches = [r for r, k in ids.items() if w == k or w.startswith(k + "-")]
        need(len(matches) <= 1, "ambiguous first queue ID")
        if not matches:
            foreign.append(w)
            return w
        return matches[0]

    all_rows = {r["id"]: r for key in QUEUES for r in q[key]}
    need(len(all_rows) == sum(len(q[k]) for k in QUEUES), "duplicate queued requests")
    selected = set()
    members = []
    for m in batch["members"]:
        w = m["id"]
        need(
            w in all_rows and w not in selected, "member absent from queue or duplicate"
        )
        selected.add(w)
        members.append([remap(w), m["before"], m["scheduled"]])
    copied = {key: [{**r, "id": remap(r["id"])} for r in q[key]] for key in QUEUES}
    deferred = [remap(w) for w in q["deferred_ids"]]
    snap = {**q, **copied, "deferred_ids": deferred}
    wait = snap["waiting"]
    observed = sorted(members)
    diag = {
        "source_kind": batch.get("source_kind"),
        "snapshot": snap,
        "status": "unknown",
        "batch_index": batch["batch_index"],
        "observed_start_ns": a - origin,
        "snapshot_ns": t - a,
        "live_limits": {"budget": budget, "cap": cap},
        "simulator_limits": {"budget": opts["budget"], "cap": opts["cap"]},
        "selected": members,
        "unselected": [remap(r) for r in all_rows if r not in selected],
        "token_budget_exhausted": used == budget,
        "sequence_cap_exhausted": len(members) == cap,
    }
    if foreign:
        return {**diag, "reason": "requests_outside_cohort"}
    if (
        any(
            snap[k]
            for k in (
                "running",
                "kv_holding_waiting",
                "async_kv_waiting",
                "deferred_ids",
            )
        )
        or q["throttle_prefills"]
        or q["pipeline_cap"]
        or q["pause"] != "UNPAUSED"
    ):
        return {**diag, "reason": "other_constraints"}
    if not all(r["status"] == "WAITING" and r["before"] == 0 for r in wait):
        return {**diag, "reason": "not_initial_prefill"}
    for r in wait:
        req = requests[r["id"]]
        need(
            req["at_ns"] <= a - origin and r["tokens"] == len(req["prompt_ids"]),
            "queued prompt or issue mismatch",
        )
    sim = _conformance(wait, requests, opts["budget"], opts["cap"])
    real = _conformance(wait, requests, budget, cap)
    visible = _visible_limits(wait, budget, cap, size, q["chunked_prefill"])
    if sorted(sim) == observed:
        reason = "equal_at_queue_snapshot"
    elif sorted(real) == observed:
        reason = "observed_limits_explain_shape"
    elif sorted(visible) == observed:
        reason = "observed_chunking_explains_shape"
    elif q["policy"] == "http_handler" and len(members) == 1:
        reason = "http_handler_single_request"
    else:
        reason = "unexplained_selection"
    return {
        **diag,
        "status": "observed",
        "reason": reason,
        "queue_with_replay_limits": sim,
        "queue_with_native_limits": real,
        "queue_with_chunking": visible,
    }
