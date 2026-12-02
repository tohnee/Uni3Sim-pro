"""Score one explicitly bounded run. All trace timestamps are integer nanoseconds."""

from math import floor


def integer(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")
    return value


def validate(trace):
    if trace["schema"] != 1 or trace["endpoint"] not in {"client", "virtual_engine_zero_delivery"}:
        raise ValueError("unknown trace schema or clock endpoint")
    start = integer(trace["window_start_ns"], "window start")
    stop = integer(trace["window_end_ns"], "window end")
    cards = integer(trace["allocated_gpus"], "allocated GPUs", 1)
    denom = integer(trace["output_denominator_gpus"], "output GPU denominator", 1)
    if stop <= start or denom > cards or not trace["requests"]:
        raise ValueError("invalid run window, GPU count or empty cohort")
    seen = set()
    for r in trace["requests"]:
        key = r["id"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError(f"invalid or repeated request ID {key!r}")
        seen.add(key)
        integer(r["input_tokens"], "input tokens")
        scheduled, issue, complete = (integer(r[k], k) for k in ("scheduled_ns", "issue_ns", "complete_ns"))
        if not start <= scheduled <= issue <= complete <= stop:
            raise ValueError(f"{key}: request outside window or clock order")
        if r["status"] not in {"ok", "error", "timeout", "cancelled"}:
            raise ValueError(f"{key}: unknown completion status")
        prev = issue
        for instant, count in r["chunks"]:
            integer(instant, "chunk time")
            integer(count, "chunk tokens", 1)
            if not prev <= instant <= complete:
                raise ValueError(f"{key}: unordered chunk or chunk outside request")
            prev = instant
        coverage = r.get("chunk_coverage", "complete")
        observed = sum(n for _, n in r["chunks"])
        total = integer(r.get("reported_output_tokens", observed), "output token count")
        if coverage not in {"complete","partial"} or total < observed or (coverage == "complete" and total != observed):
            raise ValueError(f"{key}: chunk coverage disagrees with output count")
        for field in ("infx_first_choice_ns","infx_last_choice_ns","loadgen_first_token_ns"):
            if field in r and not issue <= integer(r[field],field) <= complete:
                raise ValueError(f"{key}: out-of-range callback {field}")


def quantile(values, fraction, linear):
    if not values:
        return None
    ordered = sorted(values)
    if not linear:
        return ordered[floor(len(ordered) * fraction)]
    point = (len(ordered) - 1) * fraction
    lo = floor(point)
    return ordered[lo] + (point - lo) * (ordered[min(lo + 1, len(ordered) - 1)] - ordered[lo])


def score(trace, profile):
    validate(trace)
    if profile not in {"inferencex", "mlperf-server", "mlperf-offline"}:
        raise ValueError(f"unknown metric profile {profile!r}")
    linear = profile == "inferencex"
    requests = trace["requests"]
    begin, end = trace["window_start_ns"], trace["window_end_ns"]
    rows = []
    inputs = outputs = 0
    for request in requests:
        key = request["id"]
        chunks = request["chunks"]
        first = request.get("infx_first_choice_ns" if linear else "loadgen_first_token_ns",
                            chunks[0][0] if chunks else None)
        if request["status"] != "ok" or (linear and first is None):
            if not linear:
                raise ValueError(f"{key}: incomplete MLPerf sample")
            continue
        n = request.get("reported_output_tokens", sum(count for _, count in chunks))
        if not linear and n < 2:
            raise ValueError(f"{key}: LoadGen token mode requires >1 output tokens")
        if profile == "mlperf-server" and first is None:
            raise ValueError(f"{key}: missing FirstTokenComplete")
        if profile == "mlperf-offline":
            first = None
        origin = request["issue_ns"] if linear else request["scheduled_ns"]
        tpot = None
        if n > 1 and first is not None:
            last = request["complete_ns"]
            if linear:
                if request.get("chunk_coverage") == "partial" and "infx_last_choice_ns" not in request:
                    raise ValueError(f"{key}: partial stream needs final choices timestamp")
                last = request.get("infx_last_choice_ns", chunks[-1][0] if chunks else None)
                if last is None or last < first:
                    raise ValueError(f"{key}: invalid final choices timestamp")
            span = last - first
            tpot = span / (n - 1) if linear else span // (n - 1)
        rows.append({"id": key, "output_tokens": n, "ttft_ns": None if first is None else first - origin,
                     "tpot_ns": tpot, "last_chunk_ns": chunks[-1][0] if chunks else None,
                     "complete_ns": request["complete_ns"]})
        inputs += request["input_tokens"]
        outputs += n
    if profile == "mlperf-server":
        final = next((r for r in requests if r["id"] == trace.get("final_query_id")), None)
        if final is None:
            raise ValueError("missing final issued query ID")
        duration = final["complete_ns"] - begin
        sample_numerator = len(rows) - 1
    elif profile == "mlperf-offline":
        if len({r["scheduled_ns"] for r in requests}) != 1:
            raise ValueError("Offline requires one simultaneously scheduled query")
        duration = max(r["complete_ns"] - r["scheduled_ns"] for r in requests)
        sample_numerator = len(rows)
    else:
        duration = end - begin
        sample_numerator = len(rows)
    if duration <= 0:
        raise ValueError("zero-duration scoring window")
    ttfts = [r["ttft_ns"] for r in rows if r["ttft_ns"] is not None]
    tpots = [r["tpot_ns"] for r in rows if r["tpot_ns"] is not None]
    output_rate = outputs * 1e9 / duration
    report = {"profile": profile, "endpoint": trace["endpoint"], "official_result": False,
              "duration_ns": duration, "completed_count": len(rows), "failed_count": len(requests) - len(rows),
              "input_tokens": inputs, "output_tokens": outputs, "tpot_sample_count": len(tpots),
              "completed_sample_s": sample_numerator * 1e9 / duration, "output_tok_s": output_rate,
              "total_tok_s": (inputs + outputs) * 1e9 / duration,
              "output_tok_s_per_allocated_gpu": output_rate / trace["allocated_gpus"],
              "output_tok_s_per_source_gpu": output_rate / trace["output_denominator_gpus"],
              "per_request": rows}
    for q in (90, 99):
        for label, values in (("ttft", ttfts), ("tpot", tpots)):
            value = None if profile == "mlperf-offline" else quantile(values or ([0] if linear else []), q / 100, linear)
            report[f"p{q}_{label}_ns"] = value
    tpot90 = report["p90_tpot_ns"]
    report["p90_interactivity_tok_s"] = 1e9 / tpot90 if linear and tpot90 else None
    return report
