"""CPU-readable adapters for scheduler output, native swap geometry and journal assembly."""

from .calibration import measured_traces, kv_summary


def members(output):
    before = {r.req_id: r.num_computed_tokens for r in output.scheduled_new_reqs}
    cached = output.scheduled_cached_reqs
    before.update(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
    if set(before) != set(output.num_scheduled_tokens):
        raise ValueError("scheduled request context missing")
    return [
        dict(id=k, before=before[k], scheduled=n, ids=[]) for k, n in output.num_scheduled_tokens.items()
    ]


def swap_payload(src, dst, mapping):
    direction = {("cpu", "cuda"): "H2D", ("cuda", "cpu"): "D2H"}.get((src.device.type, dst.device.type))
    if not direction or len(mapping.shape) != 2 or mapping.shape[1] != 2:
        raise ValueError("unexpected CPU/GPU KV swap")
    return direction, int(mapping.shape[0]) * src.stride(0) * src.element_size()


def assemble(window, journal, run_id, clock_id, source_kind="vllm_cuda"):
    meta = [e for e in journal if e["kind"] == "meta"]
    seal = [e for e in journal if e["kind"] == "sealed"]
    if (
        len(meta) != 1
        or len(seal) != 1
        or meta[0]["clock_id"] != clock_id
        or meta[0]["run_id"] != run_id
        or seal[0]["run_id"] != run_id
    ):
        raise ValueError("incomplete journal, capture identity or host clock mismatch")
    cohort = {r["id"] for r in window["requests"]}
    steps = []
    copies = []
    for e in journal:
        if e["kind"] == "step":
            s = e["step"]
            seen = {m["id"] for m in s["members"]}
            if seen & cohort:
                if not seen <= cohort:
                    raise ValueError("measurement batch contains foreign requests")
                steps.append(s)
        elif e["kind"] == "copy" and e["copy"]["request_id"] in cohort:
            copies.append(dict(e["copy"]))
    step_ids = {s["id"] for s in steps}
    for c in copies:
        c["source_step"] = c["step"]
        if c["step"] not in step_ids:
            c["step"] = None
    profile = dict(meta[0]["profile"])
    if source_kind == "vllm_cuda":
        observed = [e["backends"] for e in journal if e["kind"] == "attention"]
        if observed != [[profile["attention"]]]:
            raise ValueError("missing or unexpected observed attention backend")
        profile["observed_attention"] = observed[0]
    raw = dict(
        schema=1,
        kind=source_kind,
        run_id=run_id,
        clock_id=clock_id,
        profile=profile,
        steps=sorted(steps, key=lambda s: s["start_ns"]),
        copies=copies,
        **window,
    )
    measured_traces(raw)
    kv_summary(raw)
    return raw
