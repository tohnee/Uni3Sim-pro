"""Compare client observations, locked batches and Uni3Sim's event-driven scheduler."""

from collections import Counter, defaultdict
from copy import deepcopy
from itertools import zip_longest
from pathlib import Path
from statistics import median
import os
import sys

from .locked import first_difference, reprice
from .metrics import integer, score, validate

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3-4B"
REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
VERSION = "0.11.0"
METRICS = ("p90_ttft_ns", "p90_tpot_ns", "p99_ttft_ns", "p99_tpot_ns", "output_tok_s")


def token_ids(values):
    if not isinstance(values, list) or any(type(v) is not int or v < 0 for v in values):
        raise ValueError("invalid token IDs")
    return values


def measured_traces(raw):
    profile = raw["profile"]
    if (
        raw["schema"] != 1
        or raw["kind"] not in {"synthetic_fixture", "vllm_cuda"}
        or not raw["run_id"]
        or not raw["clock_id"]
        or (profile["model"], profile["revision"], profile["vllm"], profile["dtype"])
        != (MODEL, REVISION, VERSION, "bfloat16")
        or profile["kv_mode"] not in {"resident", "cpu-offload"}
    ):
        raise ValueError("unsupported capture profile or clock")
    for field in ("max_seqs", "max_batched_tokens", "max_model_len", "kv_blocks", "block_size"):
        integer(profile[field], field, 1)
    for field in ("gpu", "torch", "cuda", "driver", "attention"):
        if not profile[field]:
            raise ValueError("incomplete hardware/runtime profile")
    client, lookup = observed_client(raw)
    return client, measured_engine(raw, client, lookup)


def observed_client(raw):
    origin = integer(raw["window_start_ns"], "window origin")
    stop = integer(raw["window_end_ns"], "window end")
    if stop <= origin or not raw["requests"]:
        raise ValueError("empty capture")
    client = dict(
        schema=1,
        endpoint="client",
        allocated_gpus=raw.get("profile", {}).get("tensor_parallel", 1),
        output_denominator_gpus=raw.get("profile", {}).get("tensor_parallel", 1),
        window_start_ns=0,
        window_end_ns=stop - origin,
        requests=[],
    )
    lookup = {}
    for row in raw["requests"]:
        key = row["id"]
        if (
            key in lookup
            or not token_ids(row["prompt_ids"])
            or len(row["prompt_ids"]) != row["prompt_tokens"]
        ):
            raise ValueError("duplicate request or input token mismatch")
        if any(not token_ids(ids) for _, ids in row["chunks"]):
            raise ValueError("empty token chunk")
        emitted = [v for _, ids in row["chunks"] for v in ids]
        if len(emitted) != row["output_tokens"] or len(emitted) < 2:
            raise ValueError("calibration requires at least two observed output tokens per request")
        r = dict(
            id=key,
            scheduled_ns=row["scheduled_ns"] - origin,
            issue_ns=row["issue_ns"] - origin,
            input_tokens=len(row["prompt_ids"]),
            chunks=[[t - origin, len(ids)] for t, ids in row["chunks"]],
            infx_first_choice_ns=row["first_choice_ns"] - origin,
            infx_last_choice_ns=row["last_choice_ns"] - origin,
            complete_ns=row["complete_ns"] - origin,
            status="ok",
        )
        if not (
            r["infx_first_choice_ns"] <= r["chunks"][0][0] <= r["chunks"][-1][0] <= r["infx_last_choice_ns"]
        ):
            raise ValueError("token timestamps outside choices")
        client["requests"].append(r)
        lookup[key] = (r, emitted)
    client["final_query_id"] = max(client["requests"], key=lambda r: r["issue_ns"])["id"]
    validate(client)
    return client, lookup


def measured_engine(raw, client, lookup):
    origin, stop = raw["window_start_ns"], raw["window_end_ns"]
    engine = deepcopy(client)
    engine["endpoint"] = "virtual_engine_zero_delivery"
    by_id = {r["id"]: r for r in engine["requests"]}
    for r in by_id.values():
        r.pop("infx_first_choice_ns")
        r.pop("infx_last_choice_ns")
        r.update(chunks=[], steps=[])
    seq = defaultdict(list)
    previous = origin
    ids_seen = set()
    for step in raw["steps"]:
        key = integer(step["id"], "step ID")
        start, end = step["start_ns"], step["release_ns"]
        if (
            key in ids_seen
            or not previous <= start <= step["runner_start_ns"] <= step["runner_end_ns"] <= end <= stop
            or not step["members"]
            or len({m["id"] for m in step["members"]}) != len(step["members"])
        ):
            raise ValueError("overlap, duplicate batch or invalid host span")
        ids_seen.add(key)
        previous = end
        check_device_span(step)
        for m in step["members"]:
            if m["id"] not in by_id:
                raise ValueError("unknown scheduler request")
            r = by_id[m["id"]]
            n = len(token_ids(m["ids"]))
            before = integer(m["before"], "context")
            scheduled = integer(m["scheduled"], "scheduled tokens", 1)
            if start - origin < r["issue_ns"]:
                raise ValueError("scheduled before client issue")
            prefill = before < r["input_tokens"]
            r["steps"].append(
                dict(
                    step_id=str(key),
                    phase="prefill" if prefill else "decode",
                    before_tokens=before,
                    scheduled_input_tokens=scheduled if prefill else 0,
                    generated_tokens=n,
                    start_ns=start - origin,
                    end_ns=end - origin,
                )
            )
            if n:
                seq[r["id"]].extend(m["ids"])
                r["chunks"].append([end - origin, n])
    for r in by_id.values():
        if seq[r["id"]] != lookup[r["id"]][1]:
            raise ValueError("scheduler and client output token IDs differ")
        observed = lookup[r["id"]][0]
        released = (t for t, n in r["chunks"] for _ in range(n))
        received = (t for t, n in observed["chunks"] for _ in range(n))
        if any(rx < tx for tx, rx in zip(released, received, strict=True)):
            raise ValueError("client received a token before scheduler release")
        r["complete_ns"] = r["chunks"][-1][0]
        if r["complete_ns"] > lookup[r["id"]][0]["complete_ns"]:
            raise ValueError("client completed before scheduler emitted final output")
    engine["window_end_ns"] = max(r["complete_ns"] for r in by_id.values())
    validate(engine)
    return engine


def check_device_span(item):
    span = integer(item["gpu_ns"], "CUDA duration", 1)
    a, b = (integer(item[k], k) for k in ("gpu_start_ns", "gpu_end_ns"))
    # CUDA elapsed_time returns float milliseconds. Long runs lose offset precision.
    if b < a or abs(b - a - span) > max(2000, round(max(b, span) * 0.000001)):
        raise ValueError("invalid device clock interval")


def merged(intervals):
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1][1] = max(end, result[-1][1])
        else:
            result.append([start, end])
    return result


def kv_summary(raw):
    if raw["profile"].get("tensor_parallel")==2 and raw["profile"]["kv_mode"]=="cpu-offload":
        ranks=[]
        shards=[]
        if any(c.get("rank") not in (0,1) for c in raw["copies"]):
            raise ValueError("missing rank owner of TP2 KV copy")
        for rank in (0,1):
            copies=[c for c in raw["copies"] if c["rank"]==rank]
            local=dict(raw,steps=[s["rank_steps"][rank] for s in raw["steps"]],copies=copies)
            ranks.append(dict(rank=rank,**local_kv_summary(local)))
            totals=Counter()
            group=raw["profile"]["rank_allocator"][rank]["groups"][0]
            block=group["layers"]*group["layer_page_bytes"]
            for c in copies:
                if c["bytes"]%block:
                    raise ValueError("partial TP2 KV shard copy for the pinned block layout")
                totals[c["request_id"],c["direction"]]+=c["bytes"]
            shards.append(totals)
        if shards[0]!=shards[1]:
            raise ValueError("rank KV shard totals disagree by request or direction")
        return dict(bytes={d:sum(r["bytes"][d] for r in ranks) for d in ("H2D","D2H")},
                    jobs=raw["copies"],per_rank=ranks,transfer_union_ns=None,overlap_with_runner_ns=None,
                    sum_transfer_rank_ns=sum(r["transfer_union_ns"] for r in ranks),
                    sum_overlap_runner_rank_ns=sum(r["overlap_with_runner_ns"] for r in ranks))
    return local_kv_summary(raw)


def local_kv_summary(raw):
    requests = {r["id"] for r in raw["requests"]}
    step_ids = {s["id"] for s in raw["steps"]}
    counts = Counter()
    jobs = set()
    for c in raw["copies"]:
        if (
            c["request_id"] not in requests
            or c["direction"] not in ("H2D", "D2H")
            or c["job"] in jobs
            or (c["step"] is not None and c["step"] not in step_ids)
        ):
            raise ValueError("unknown or duplicate KV job")
        jobs.add(c["job"])
        counts[c["direction"]] += integer(c["bytes"], "copy bytes", 1)
        check_device_span(c)
    if raw["profile"]["kv_mode"] == "resident" and jobs:
        raise ValueError("resident capture reports offload transfers")
    copies = merged((x["gpu_start_ns"], x["gpu_end_ns"]) for x in raw["copies"])
    computes = merged((x["gpu_start_ns"], x["gpu_end_ns"]) for x in raw["steps"])
    i = j = overlap = 0
    while i < len(copies) and j < len(computes):
        a, b = copies[i]
        c, d = computes[j]
        overlap += max(0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return dict(
        bytes={k: counts[k] for k in ("H2D", "D2H")},
        jobs=raw["copies"],
        transfer_union_ns=sum(b - a for a, b in copies),
        overlap_with_runner_ns=overlap,
    )


def signature(members, prompts):
    return tuple(
        sorted(
            ("p" if m["before"] < prompts[m["id"]] else "d", m["before"], m["scheduled"]) for m in members
        )
    )


def shape_features(shape):
    return tuple(
        v
        for kind in ("p", "d")
        for v in (
            sum(p == kind for p, _, _ in shape),
            sum(n for p, _, n in shape if p == kind),
            sum(c for p, c, _ in shape if p == kind),
        )
    )


class StepCosts:
    def __init__(self, raw):
        prompts = {r["id"]: len(r["prompt_ids"]) for r in raw["requests"]}
        samples = defaultdict(list)
        for s in raw["steps"]:
            samples[signature(s["members"], prompts)].append(s["gpu_ns"])
        self.table = {k: round(median(v)) for k, v in samples.items()}

    def lookup(self, shape):
        if shape in self.table:
            return self.table[shape], "exact", shape
        features = shape_features(shape)

        def distance(other):
            # Prefer matching phase mix, then batch size, scheduled work, context.
            f = shape_features(other)
            return (
                sum(bool(features[i]) != bool(f[i]) for i in (0, 3)),
                sum(abs(features[i] - f[i]) for i in (0, 3)),
                sum(abs(features[i] - f[i]) for i in (1, 4)),
                sum(abs(features[i] - f[i]) for i in (2, 5)),
                other,
            )

        nearest = min(self.table, key=distance)
        return self.table[nearest], "nearest", nearest


def free_replay(raw, client, costs, backend, *, price_members=None):
    repo = ROOT / "upstream/uni3sim"
    if not (repo / "src/serving").is_dir():
        raise ValueError("prepare the pinned Uni3Sim checkout first")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from src.serving.request_gen.request_stream import RequestSpec, RequestStream, request_stream_sha256
    from src.serving.schedule.backend_protocol import BackendConfig
    from src.serving.schedule.single_pool_engine import run_single_pool_schedule

    p = raw["profile"]
    cfg = BackendConfig(
        "main",
        "colocated",
        p["max_batched_tokens"],
        p["max_seqs"],
        p["kv_blocks"],
        kv_block_size_tokens=p["block_size"],
        kv_bytes_per_token=p.get("kv_bytes_per_token_per_rank", 147456 // p.get("tensor_parallel", 1)),
        scheduler_pipeline_depth=1,
    )
    if os.environ.get("UNI3SIM_PRO_COLD_RESTORE"):
        raise ValueError("calibrated replay requires a separate run from the synthetic cold restore hook")
    if backend == "conformance":
        from evaluation.serving.simulation.simulation_execution import ConformanceBackend

        scheduler = ConformanceBackend(cfg)
        label = "uni3sim.ConformanceBackend"
    elif backend == "vllm":
        from src.serving.backend.vllm import VLLMBackend, VLLMSchedulerConfig

        model = str(repo / "configs/model/qwen3-4b.json")
        use_prefix = p["kv_mode"] == "cpu-offload"
        scheduler = VLLMBackend.from_model(
            cfg,
            VLLMSchedulerConfig(
                model,
                tensor_parallel_size=p.get("tensor_parallel", 1),
                max_model_len=p["max_model_len"],
                enable_prefix_caching=use_prefix,
                prefix_cache_mode="token_ids" if use_prefix else "trace",
                scheduler_version=VERSION,
            ),
            in_process=True,
            pypi_wheel=True,
        )
        label = "uni3sim.VLLMBackend.0.11.0"
    else:
        raise ValueError("unknown free scheduler")
    live = deepcopy(client)
    live["endpoint"] = "virtual_engine_zero_delivery"
    rows = {r["id"]: r for r in live["requests"]}
    prompts = {k: r["input_tokens"] for k, r in rows.items()}
    requests = []
    for r in raw["requests"]:
        row = rows[r["id"]]
        row.pop("infx_first_choice_ns",None)
        row.pop("infx_last_choice_ns",None)
        row.update(chunks=[], steps=[])
        requests.append(
            RequestSpec(
                row.get("admitted_ns", row["issue_ns"]) / 1e9,
                r["id"],
                row["input_tokens"],
                r["output_tokens"],
                prompt_token_ids=tuple(r["prompt_ids"]),
                output_token_ids=tuple(t for _, ids in r["chunks"] for t in ids),
            )
        )
    events = []

    def price(step):
        members = [
            dict(
                id=m.request_id,
                before=m.computed_tokens,
                scheduled=m.input_tokens if m.phase == "prefill" else m.output_tokens,
                phase=m.phase,
                generated=step.generated_tokens.get(m.request_id, 0),
            )
            for m in step.schedule.requests
        ]
        shape = signature(members, prompts)
        if price_members is None:
            duration, method, reference = costs.lookup(shape)
        else:
            duration, method, reference = price_members(members), "analytical_member_cost", shape
        events.append(
            dict(
                id=step.schedule.step_id,
                members=members,
                cost_ns=duration,
                match=method,
                reference_shape=reference,
            )
        )
        return duration / 1e9

    stream = RequestStream(requests)
    try:
        trace = run_single_pool_schedule(scheduler, stream, price, 1, async_output_release="self")
    finally:
        scheduler.close()
    if len(trace.entries) != len(events):
        raise ValueError("native scheduler lost a priced batch")
    for entry, event in zip(trace.entries, events, strict=True):
        if entry.backend_step.schedule.step_id != event["id"]:
            raise ValueError("native batch identity mismatch")
        start, end = round(entry.start_time_s * 1e9), round(entry.end_time_s * 1e9)
        event.update(start_ns=start, end_ns=end)
        for m in event["members"]:
            r = rows[m["id"]]
            r["steps"].append(
                dict(
                    step_id=event["id"],
                    phase=m["phase"],
                    before_tokens=m["before"],
                    scheduled_input_tokens=m["scheduled"] if m["phase"] == "prefill" else 0,
                    generated_tokens=m["generated"],
                    start_ns=start,
                    end_ns=end,
                )
            )
            if m["generated"]:
                r["chunks"].append([end, m["generated"]])
            r["complete_ns"] = end
    for x in raw["requests"]:
        if sum(n for _, n in rows[x["id"]]["chunks"]) != x["output_tokens"]:
            raise ValueError("free scheduler emitted different output count")
    live["window_end_ns"] = max(r["complete_ns"] for r in rows.values())
    return live, events, label, request_stream_sha256(stream)


def first_shape_difference(observed, free):
    def fields(step):
        if step is None:
            return None
        return sorted([m["id"], m["before"], m["scheduled"]] for m in step["members"])

    for i, (a, b) in enumerate(zip_longest(observed, free)):
        fixed, replayed = fields(a), fields(b)
        if fixed != replayed:
            return dict(index=i, fixed=fixed, free=replayed)
    return None


def request_diagnostics(client, scores):
    by_branch = {name: {r["id"]: r for r in s["per_request"]} for name, s in scores.items()}
    result = {}
    for r in client["requests"]:
        key = r["id"]
        first, last = r["chunks"][0][0], r["chunks"][-1][0]
        count = sum(n for _, n in r["chunks"])
        result[key] = dict(
            issue_ns=r["issue_ns"],
            client_first_token_ns=first,
            client_last_token_ns=last,
            client_first_choice_ns=r["infx_first_choice_ns"],
            client_last_choice_ns=r["infx_last_choice_ns"],
            client_done_ns=r["complete_ns"],
            client_token_ttft_ns=first - r["issue_ns"],
            client_token_tpot_ns=(last - first) / (count - 1),
            branch_errors={
                name: {m: rows[key][m] - by_branch["client"][key][m] for m in ("ttft_ns", "tpot_ns")}
                for name, rows in by_branch.items()
                if name != "client"
            },
        )
    return result


def score_errors(scores, metrics=METRICS):
    observed = scores["client"]
    return {branch: {metric: dict(signed=values[metric] - observed[metric],
                                 percent=100 * (values[metric] - observed[metric]) / observed[metric]
                                 if observed[metric] else None)
                     for metric in metrics}
            for branch, values in scores.items() if branch != "client"}


def compare_runs(raw, training=None, backend="conformance", *, costs=None):
    client, engine = measured_traces(raw)
    kv = kv_summary(raw)
    if training is not None:
        measured_traces(training)
        kv_summary(training)
        if training["profile"] != raw["profile"] or training["kind"] != raw["kind"]:
            raise ValueError("training and evaluation profile mismatch")
        if raw["run_id"] == training["run_id"]:
            raise ValueError("training run must have distinct identity")
    costs = costs if costs is not None else StepCosts(training if training is not None else raw)
    prompts = {r["id"]: len(r["prompt_ids"]) for r in raw["requests"]}
    gpu = {str(s["id"]): s["gpu_ns"] for s in raw["steps"]}
    prices = {str(s["id"]): costs.lookup(signature(s["members"], prompts)) for s in raw["steps"]}
    locked_gpu = reprice(engine, gpu)
    fitted = {k: p[0] for k, p in prices.items()}
    locked_profile = reprice(engine, fitted)
    locked_no_idle = reprice(engine, fitted, preserve_idle=False)
    free, steps, label, cohort_hash = free_replay(raw, client, costs, backend)
    views = dict(
        client=client,
        locked_host=engine,
        locked_gpu=locked_gpu,
        locked_profile=locked_profile,
        locked_no_idle=locked_no_idle,
        free=free,
    )
    scores = {k: score(v, "inferencex") for k, v in views.items()}
    errors = score_errors(scores)
    parts = (
        ("engine_to_client", "locked_host", "client"),
        ("step_host_vs_gpu", "locked_gpu", "locked_host"),
        ("cost_fit", "locked_profile", "locked_gpu"),
        ("remove_observed_idle", "locked_no_idle", "locked_profile"),
        ("free_batch_policy", "free", "locked_no_idle"),
    )
    increments = {name: {m: scores[a][m] - scores[b][m] for m in METRICS} for name, a, b in parts}
    durations = []
    for step in raw["steps"]:
        host = step["release_ns"] - step["start_ns"]
        runner = step["runner_end_ns"] - step["runner_start_ns"]
        predicted, match, ref = prices[str(step["id"])]
        durations.append(
            dict(
                id=step["id"],
                members=step["members"],
                host_ns=host,
                runner_host_ns=runner,
                gpu_ns=step["gpu_ns"],
                host_minus_gpu_ns=host - step["gpu_ns"],
                predicted_ns=predicted,
                fit_error_ns=predicted - step["gpu_ns"],
                match=match,
                reference_shape=ref,
            )
        )
    return dict(
        schema=1,
        source_kind=raw["kind"],
        run_id=raw["run_id"],
        training_run_id=(training or raw)["run_id"],
        fit="separate_run" if training is not None else "same_run_diagnostic",
        profile=raw["profile"],
        free_backend=label,
        branches=scores,
        errors=errors,
        delta_components=increments,
        replay_input_sha256=cohort_hash,
        first_shape_difference=first_shape_difference(raw["steps"], steps),
        request_diagnostics=request_diagnostics(client, scores),
        observed_steps=durations,
        first_batch_difference=first_difference(engine, free)["first_batch_difference"],
        coverage=dict(
            locked=dict(Counter(v[1] for v in prices.values())),
            free=dict(Counter(s["match"] for s in steps)),
        ),
        free_steps=steps,
        kv=kv,
        traces=views,
    )
