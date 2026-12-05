"""TP8 evidence gates for dispatch, separate profiler, and long Qwen decisions."""

from collections import Counter, defaultdict
from statistics import median

from .rank_analysis import COMM, difference, dt, need

OPS = ("all_reduce", "all_gather")
SMALL = 65536


def combine(states):
    states = set(states)
    if "fail" in states:
        return "fail"
    if not states or "unknown" in states:
        return "unknown"
    return "pass"


def identity(e):
    return [
        e.get(k)
        for k in (
            "kind",
            "payload_bytes",
            "ranks",
            "dtype",
            "input_shape",
            "dim",
            "layer",
            "group",
        )
    ]


def observed(batches, disabled, small):
    outcomes = {k: [] for k in OPS}
    errors = []
    calls = Counter()
    sequences = {}
    for batch, rows in batches.items():
        need(
            [x["rank"] for x in rows] == list(range(8)),
            "expected eight unique rank observations",
        )
        lists = [[x for x in row["events"] if x["kind"] in COMM] for row in rows]
        profiles = [[identity(e) + [e.get("backend")] for e in ls] for ls in lists]
        for r, seq in enumerate(profiles):
            d = difference(profiles[0], seq)
            if d:
                for k in OPS:
                    outcomes[k].append("fail")
                errors.append(
                    {
                        "rank": r,
                        "members": batch,
                        "reason": "rank dispatch differs",
                        "difference": d,
                    }
                )
                break
        else:
            groups = sequences[batch] = []
            for i, msgs in enumerate(zip(*lists, strict=True)):
                e = msgs[0]
                kind = e["kind"]
                backend = e.get("backend") or "unknown"
                groups.append(msgs)
                calls[kind, backend, e["payload_bytes"] <= small] += 1
                if kind not in OPS:
                    continue
                expected = e["payload_bytes"] * (8 if kind == "all_gather" else 1)
                if disabled and backend == "custom" and kind == "all_reduce":
                    errors.append(
                        {
                            "members": batch,
                            "index": i,
                            "reason": "custom hit while disabled",
                        }
                    )
                    outcomes[kind].append("fail")
                if e.get("ranks") != list(range(8)):
                    outcomes[kind].append("unknown")
                    continue
                for rank, m in enumerate(msgs):
                    if m.get("output_bytes") is None or backend == "unknown":
                        outcomes[kind].append("unknown")
                    if (
                        m.get("output_bytes") is not None
                        and m["output_bytes"] != expected
                    ):
                        outcomes[kind].append("fail")
                        errors.append(
                            {
                                "rank": rank,
                                "members": batch,
                                "index": i,
                                "reason": "invalid output bytes",
                                "observed": m["output_bytes"],
                                "expected": expected,
                            }
                        )
    return (
        sequences,
        outcomes,
        {
            "first_violation": next(iter(errors), None),
            "group_calls": [
                {"kind": k, "backend": b, "small": s, "count": n}
                for (k, b, s), n in sorted(calls.items())
            ],
        },
    )


def core(msgs):
    if all("core_start_ns" in m and "core_end_ns" in m for m in msgs):
        return max(m["core_end_ns"] - m["core_start_ns"] for m in msgs)
    return None


def compare_switch(allowed, disabled, small=SMALL):
    left, a, la = observed(allowed, False, small)
    right, b, lb = observed(disabled, True, small)
    matched = paired = 0
    first = None
    samples = defaultdict(list)
    for members, als in left.items():
        if members not in right:
            continue
        bls = right[members]
        matched += 1
        diff = difference(
            [identity(group[0]) for group in als], [identity(group[0]) for group in bls]
        )
        if diff:
            first = first or dict(members=members, **diff)
            continue
        paired += 1
        for aa, bb in zip(als, bls, strict=True):
            kind, size = aa[0]["kind"], aa[0]["payload_bytes"]
            if kind not in OPS or aa[0].get("ranks") != list(range(8)):
                continue
            x = aa[0].get("backend") or "unknown"
            y = bb[0].get("backend") or "unknown"
            expected = size * (8 if kind == "all_gather" else 1)
            if "unknown" in (x, y) or any(
                m.get("output_bytes") != expected for m in (*aa, *bb)
            ):
                continue
            samples[kind, size, x, y].append(
                (max(map(dt, aa)), max(map(dt, bb)), core(aa), core(bb))
            )

    def maybe(arr):
        return median(arr) if None not in arr else None

    table = {op: [] for op in OPS}
    hits = set()
    for (k, size, x, y), values in sorted(samples.items()):
        if size <= small and (k == "all_gather" or x == "custom" and y != "custom"):
            hits.add(k)
        u, v, c, d = zip(*values, strict=True)
        table[k].append(
            {
                "input_bytes": size,
                "small": size <= small,
                "allowed_backend": x,
                "disabled_backend": y,
                "allowed_median_ns": median(u),
                "disabled_median_ns": median(v),
                "disabled_minus_allowed_ns": median(z - w for w, z, _, _ in values),
                "pairs": len(values),
                "allowed_core_median_ns": maybe(c),
                "disabled_core_median_ns": maybe(d),
            }
        )
    statuses = {
        k: combine([*a[k], *b[k], "pass" if k in hits else "unknown"]) for k in OPS
    }
    return dict(
        status=combine(statuses.values()),
        **statuses,
        scope="same batch membership, same ordinal, layer, group, dtype and shape. Medians of maximum per-rank durations across matched calls. Dispatch names identify successful Python API paths.",
        small_bytes_inclusive=small,
        allowed=la,
        disabled=lb,
        allowed_batches=len(allowed),
        disabled_batches=len(disabled),
        matched_batches=matched,
        identical_sequence_batches=paired,
        first_sequence_mismatch=first,
        comparisons=table,
    )


def read(path):
    import json

    with path.open() as f:
        return json.load(f)


def profile_row(folder, row):
    import hashlib

    from .rank_analysis import rank_windows
    from .rank_profile import summarize

    win = rank_windows(row)
    report = {
        "rank": row["rank"],
        "batch_index": row["batch_index"],
        "status": "unknown",
        "kernel_overlap_ns": None,
        "scope_overlap_ns": win["scope_overlap_ns"],
        "distinct_stream_overlap_excluding_comm_ns": win[
            "distinct_stream_overlap_excluding_comm_ns"
        ],
    }
    name = row.get("profiler_trace")
    if not name:
        return {**report, "reason": "missing rank profile"}
    need(
        name == f"kernels-rank-{row['rank']}-batch-{row['batch_index']}.json",
        "misattributed profile",
    )
    path = folder / name
    if not path.is_file() or not row.get("profiler_sha256"):
        return {**report, "reason": "profile missing or checksum unavailable"}
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    need(sha == row["profiler_sha256"], "profiler checksum mismatch")
    chrome = read(path)
    fixture = chrome.get("source_kind") == "cpu_fixture"
    need(
        fixture == (row["source_kind"] == "cpu_fixture"),
        "profiler and worker source differ",
    )
    p = summarize(chrome)
    if row.get("device_index") is not None and p["device"] is not None:
        need(
            p["device"] == str(row["device_index"]),
            "kineto device index differs from worker",
        )
    available = (
        p["kernel_overlap_ns"] is not None and win["scope_overlap_ns"] is not None
    )
    return {
        **report,
        "trace": name,
        "sha256": sha,
        "kernel_overlap_ns": p["kernel_overlap_ns"],
        "attribution": p["status"],
        "lookup_kernels_ns": p["prefetch_ns"],
        "compute_kernels_ns": p["compute_ns"],
        "classified_kernels": p["classified_kernels"],
        "status": "pass" if available else "unknown",
    }


def profile(folder, workers):
    reports = []
    requested = set()
    for rows in workers.values():
        need([r["rank"] for r in rows] == list(range(8)), "expected TP8 profile group")
        for r in rows:
            requested.update(r.get("profiler_batches", []))
        if any(r.get("profiler_trace") for r in rows):
            reports.extend(profile_row(folder, row) for row in rows)
    missing = requested - {rep["batch_index"] for rep in reports}
    return {
        "status": combine([rep["status"] for rep in reports])
        if not missing
        else "unknown",
        "missing_measured_batches": sorted(missing),
        "scope": "per-rank correlated kernel intersections in profiler sessions, includes lookup preparation, excludes memcpy and communication kernels. Pass means observed prefetch and compute on every profiled rank. Partial attribution leaves unmatched kernels and does not measure the complete memory transfer.",
        "per_rank": reports,
    }


def qwen_boundary(coverage, prompt_len):
    q = coverage["qsa"]
    m = coverage["moe"]
    issues = []
    if prompt_len < 2052 or not q.get("budget_limited_rows"):
        issues.append(("unknown", "no query above 512 completed blocks in prompt"))
    if q["cardinality_mismatches"]:
        issues.append(("fail", "selected block count differs"))
    for key, n, out in [("qsa", 10, q), ("moe", 40, m)]:
        if out["rank_mismatches"]:
            issues.append(("fail", f"{key} rank sets disagree"))
        if (
            out["rows"] != out["expected_rows"]
            or not out["imported"]
            or out["missing_layer_batches"]
        ):
            issues.append(("unknown", f"{key} coverage incomplete"))
        field = "budget_limited_rows" if key == "qsa" else "assignments"
        for phase in ("prefill", "decode"):
            ls = (out.get("by_phase_layer") or {}).get(phase, {})
            if len(ls) != n or any(not s.get(field) for s in ls.values()):
                issues.append(("unknown", f"{phase} {key} lacks rows for {field}"))
    return {
        "status": combine(["pass", *(s for s, _ in issues)]),
        "max_prompt_tokens": prompt_len,
        "issues": [msg for _, msg in issues],
        "coverage": coverage,
    }


def normalized(spec, disabled):
    flags = spec["serve_argv"]
    need(
        flags.count("--disable-custom-all-reduce") == int(disabled),
        "launch does not request expected custom AR state",
    )
    argv = []
    it = iter(flags)
    for arg in it:
        if arg == "--port":
            next(it)
        elif arg != "--disable-custom-all-reduce":
            argv.append(arg)
    return {
        "argv": argv,
        "env": spec.get("serve_env"),
        "engine": spec.get("vllm_version"),
    }


def load(folder):
    """Reconstruct signatures from worker payloads with provenance checked by analyze_session."""
    import json
    from pathlib import Path

    from .rank_analysis import analyze_session, shape
    from .text_replay import digest

    folder = Path(folder)
    analysis = analyze_session(folder)
    cfg = {
        k: analysis[k]
        for k in ("model", "revision", "world_size", "target", "hardware_run_performed")
    }
    need(cfg["world_size"] == 8, "expected TP8")
    launch = read(folder / "launch.json")
    disabled = launch["disable_custom_all_reduce"]
    need(type(disabled) is bool, "missing explicit custom AR switch")
    obs = folder / "observed"
    req = read(obs / "trace.json")["requests"]
    ctrl = read(folder / "control" / "client.json")["workload"]["requests"]
    for arm in ("observed", "control"):
        cfg[arm] = normalized(launch[arm], disabled)
    if cfg["hardware_run_performed"]:
        manifest = read(obs / "server.json")
        cfg["runtime"] = normalized(manifest, disabled)
        cfg["hardware"] = manifest["hardware"]
    need(
        not list((folder / "control").glob("kernels-*.json")),
        "control has profiler files",
    )
    issues = {r["id"]: r["at_ns"] for r in req}
    cohort = {
        r["id"]: [r["scheduled_at_ns"], r["prompt_ids"], len(r["output_ids"])]
        for r in req
    }
    buckets = {
        b["worker_batch_index"]: tuple(tuple(r) for r in shape(b["members"]))
        for b in analysis["diagnosis"]["batches"]
    }
    groups = {k: [] for k in buckets.values()}
    devices = []
    prof = bool(list(obs.glob("kernels-*.json")))
    samples = {}
    wire_ids = read(obs / "client.json")["engine_ids"]
    for rank in range(8):
        with (obs / f"rank-{rank}.jsonl").open() as f:
            for line in f:
                row = json.loads(line)
                if row.get("profiler_trace") or row.get("profiler_batches"):
                    prof = True
                key = buckets.get(row["batch_index"])
                if key is None:
                    continue
                qwen = row.pop("observations", {})
                if rank == 0 and qwen and len(samples) < 2:
                    _boundary_examples(qwen, row, wire_ids, cohort, samples)
                if len(devices) <= rank:
                    devices.append(row["device_uuid"])
                groups[key].append(row)
    cfg["devices"] = devices
    reference = {
        "matched_sequence_batches": 0,
        "total_batches": len(buckets),
        "first_mismatch": None,
    }
    for b in analysis["diagnosis"]["batches"]:
        m = b["messages"]
        if m["ordinal_pairs"]:
            reference["matched_sequence_batches"] += 1
        if m["first_reference_mismatch"] and reference["first_mismatch"] is None:
            reference["first_mismatch"] = {
                "batch": b["index"],
                **m["first_reference_mismatch"],
            }
    q = analysis["qwen_observations"]
    return {
        "configuration": cfg,
        "disable": disabled,
        "ids": [analysis["session_id"], analysis["control_session"]],
        "plan": launch["plan_sha256"],
        "cohort": digest(cohort),
        "order": launch["session_order"],
        "warmup": launch["warmup"],
        "issues_ns": issues,
        "control_issues_ns": {r["id"]: r["at_ns"] for r in ctrl},
        "outputs": {r["id"]: r["output_ids"] for r in req},
        "control_match": analysis["independent_control"]["matched_output_ids"],
        "control_scores": analysis["independent_control"]["scores"]["control"][
            "inferencex"
        ],
        "groups": groups,
        "reference": reference,
        "is_profile": prof,
        "profile": profile(obs, groups) if prof else {"status": "unknown"},
        "max_prompt_tokens": max(len(r["prompt_ids"]) for r in req),
        "boundary": q["coverage"] if q else None,
        "examples": samples,
    }


def _boundary_examples(observations, row, wire_ids, cohort, samples):
    offset = 0
    for member in row.get("runner_members") or []:
        rid = next(
            k
            for k, w in wire_ids.items()
            if w == member["id"] or member["id"].startswith(w + "-")
        )
        for j in range(member["scheduled"]):
            pos = member["before"] + j
            phase = "prefill" if pos < len(cohort[rid][1]) else "decode"
            if pos < 2051 or phase in samples:
                continue
            blocks = observations.get("qsa", {}).get("3")
            experts = observations.get("moe", {}).get("3")
            if blocks and experts:
                ids = blocks[offset + j]
                n = (pos + 1) // 4
                omitted = sorted(set(range(n)) - set(ids))
                samples[phase] = {
                    "rank": 0,
                    "request": rid,
                    "position": pos,
                    "layer": 3,
                    "candidates": n,
                    "selected": len(ids),
                    "omitted_count": len(omitted),
                    "omitted_first_eight": omitted[:8],
                    "selected_first_eight": ids[:8],
                    "experts": experts[offset + j],
                }
        offset += member["scheduled"]


def evaluate(allowed, disabled, profile_run=None, boundary=None):
    from .qwen4_model import MODEL

    need(
        not allowed["disable"] and disabled["disable"],
        "expected allowed and disabled switch",
    )
    cfg = allowed["configuration"]
    qwen = cfg["model"] == MODEL
    seen = set()
    cases = {}
    paired = (
        allowed["outputs"] == disabled["outputs"]
        and allowed["control_match"]
        and disabled["control_match"]
    )
    for arm, run in [
        ("allowed", allowed),
        ("disabled", disabled),
        ("profile", profile_run),
        ("boundary", boundary),
    ]:
        if run is None:
            continue
        need(
            run["configuration"] == cfg,
            f"{arm} model, devices, configuration or provenance differs",
        )
        need(run["disable"] == (arm == "disabled"), f"wrong {arm} switch")
        need(arm == "profile" or not run["is_profile"], "profiler in a non-profile arm")
        if arm != "boundary":
            need(
                run["plan"] == allowed["plan"] and run["cohort"] == allowed["cohort"],
                "arrival or token plan differs",
            )
        for sid in run["ids"]:
            need(sid and sid not in seen, "reused session")
            seen.add(sid)
        cases[arm] = {
            "observed_session": run["ids"][0],
            "control_session": run["ids"][1],
            "plan_sha256": run["plan"],
            "session_order": run["order"],
            "warmup": run["warmup"],
        }
    need(allowed["warmup"] == disabled["warmup"], "unequal switch warmup")
    switch = compare_switch(allowed["groups"], disabled["groups"])
    if not paired:
        switch["comparisons"] = {k: [] for k in OPS}
        switch["status"] = "fail"
    details = profile_run["profile"] if profile_run else {"status": "unknown"}
    checks = {
        "output_identity": "pass" if paired else "fail",
        "small_all_reduce_switch": switch["all_reduce"],
        "small_all_gather_dispatch": switch["all_gather"],
        "separate_kernel_overlap": details["status"],
    }
    if profile_run and (
        not profile_run["control_match"] or profile_run["outputs"] != allowed["outputs"]
    ):
        checks["output_identity"] = "fail"
    q = None
    if qwen:
        q = {"status": "unknown"}
        if boundary and boundary["boundary"]:
            q = qwen_boundary(boundary["boundary"], boundary["max_prompt_tokens"])
            q["examples"] = boundary.get("examples", {})
            if not boundary["control_match"]:
                checks["output_identity"] = "fail"
        checks["long_qwen_choices"] = q["status"]
    keys = ("p90_ttft_ns", "p90_tpot_ns", "output_tok_s")
    metrics = {}
    for k in keys:
        a = allowed["control_scores"][k]
        b = disabled["control_scores"][k]
        metrics[k] = b - a if a is not None and b is not None else None
    return {
        "schema": 1,
        "model": cfg["model"],
        "revision": cfg["revision"],
        "target": cfg["target"],
        "hardware_run_performed": cfg["hardware_run_performed"],
        "scope": "evidence availability and integrity, separate from predictive accuracy. Deltas are disabled minus allowed, one pair of sessions is descriptive.",
        "checks": checks,
        "status": combine(checks.values()),
        "cases": cases,
        "dispatch": switch,
        "profile": details,
        "long_qwen": q,
        "reference_sequence": {
            "allowed": allowed["reference"],
            "disabled": disabled["reference"],
        },
        "observed_issue_delta_ns": {
            k: disabled["issues_ns"][k] - v for k, v in allowed["issues_ns"].items()
        },
        "control_issue_delta_ns": {
            k: disabled["control_issues_ns"][k] - v
            for k, v in allowed["control_issues_ns"].items()
        },
        "control_metric_delta": metrics if paired else None,
    }


def acceptance(enabled_dir, disabled_dir, profile_dir, boundary_dir=None):
    return evaluate(
        load(enabled_dir),
        load(disabled_dir),
        load(profile_dir) if profile_dir else None,
        load(boundary_dir) if boundary_dir else None,
    )


def main():
    import argparse
    from pathlib import Path

    from scripts.measure_collectives import save_new

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="model directory in an uncompressed calibration run"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.folder
    boundary = root / "boundary"
    summary = acceptance(
        root / "train-allowed",
        root / "train-disabled",
        root / "profile",
        boundary if boundary.is_dir() else None,
    )
    save_new(args.out, summary)


if __name__ == "__main__":
    main()
