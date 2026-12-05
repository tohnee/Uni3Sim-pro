"""Join client token timestamps to a synchronous GLM V1 scheduler on a dedicated server."""

import argparse
import json
import os
from http.client import HTTPConnection
from pathlib import Path
from uuid import uuid4

from scripts.measure_collectives import save_new

from . import glm_model
from .metrics import integer, score
from .vllm_client import check_plan, collect_workload


def members(out):
    cached = out.scheduled_cached_reqs
    if (
        any(out.scheduled_spec_decode_tokens.values())
        or out.preempted_req_ids
        or getattr(cached, "resumed_req_ids", ())
    ):
        raise ValueError(
            "speculative, preempted or resumed steps exceed this trace contract"
        )
    positions = dict(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
    positions.update((r.req_id, r.num_computed_tokens) for r in out.scheduled_new_reqs)
    return [
        {
            "id": k,
            "before": integer(positions[k], "context"),
            "scheduled": integer(n, "scheduled tokens", 1),
        }
        for k, n in out.num_scheduled_tokens.items()
    ]


def join(cap, rows, *, model=glm_model):
    workload = cap["workload"]
    meta, *batches = rows
    if meta.get("session_id") != cap.get("session_id"):
        raise ValueError("client and scheduler session IDs differ")
    if (
        meta["kind"] != "meta"
        or (meta["model"], meta["revision"], meta["world_size"])
        != (model.MODEL, model.REVISION, cap["world_size"])
        or workload["model"] != model.MODEL
        or workload["revision"] != model.REVISION
    ):
        raise ValueError("client and scheduler use different model or device contracts")
    ends = {
        r["id"]: len(r["prompt_ids"]) + len(r["output_ids"]) - 1
        for r in workload["requests"]
    }
    before = dict.fromkeys(ends, 0)
    ids = cap["engine_ids"]
    if ids.keys() != ends.keys() or len(set(ids.values())) != len(ids):
        raise ValueError("client request identity mismatch")
    steps = []
    for batch in batches:
        if batch["kind"] != "batch":
            raise ValueError("unexpected scheduler row")
        selected = []
        for m in batch["members"]:
            matches = [
                key
                for key, wire in ids.items()
                if m["id"] == wire or m["id"].startswith(wire + "-")
            ]
            if not matches:
                continue
            if len(matches) != 1:
                raise ValueError("ambiguous scheduler request ID")
            (k,) = matches
            n = integer(m["scheduled"], "scheduled tokens", 1)
            if (
                m["before"] != before[k]
                or before[k] + n > ends[k]
                or any(s["id"] == k for s in selected)
            ):
                raise ValueError("invalid or noncontiguous scheduler accounting")
            before[k] += n
            selected.append({"id": k, "before": m["before"], "scheduled": n})
        if selected:
            if len(selected) != len(batch["members"]):
                raise ValueError("untracked requests share a measured batch")
            steps.append({"members": selected})
    if before != ends or not steps:
        raise ValueError("incomplete measured schedule")
    return dict(
        workload,
        source_kind="external_schedule",
        steps=steps,
        world_size=cap["world_size"],
        **({"session_id": cap["session_id"]} if "session_id" in cap else {}),
    )


def client_report(raw, plan, world, *, model=glm_model):
    engine_ids, requests, scores_input = {}, [], []
    start = raw["window_start_ns"]
    for spec, r in zip(plan["requests"], raw["requests"], strict=True):
        key = spec["id"]
        engine_ids[key] = r["id"]
        chunks = r["chunks"]
        requests.append(
            {
                "id": key,
                "at_ns": r["issue_ns"] - start,
                "scheduled_at_ns": r["scheduled_ns"] - start,
                "prompt_ids": r["prompt_ids"],
                "output_ids": [t for _, ids in chunks for t in ids],
            }
        )
        scores_input.append(
            {
                "id": key,
                "status": "ok",
                "scheduled_ns": r["scheduled_ns"],
                "issue_ns": r["issue_ns"],
                "complete_ns": r["complete_ns"],
                "input_tokens": r["prompt_tokens"],
                "infx_first_choice_ns": r["first_choice_ns"],
                "infx_last_choice_ns": r["last_choice_ns"],
                "chunks": [[at, len(ids)] for at, ids in chunks],
            }
        )
    workload = {
        "schema": 1,
        "model": model.MODEL,
        "revision": model.REVISION,
        "modality": "text",
        "speculative_tokens": 0,
        "source_kind": "external_workload",
        "requests": requests,
    }
    trace = {
        "schema": 1,
        "endpoint": "client",
        "window_start_ns": start,
        "window_end_ns": raw["window_end_ns"],
        "final_query_id": max(scores_input, key=lambda r: r["issue_ns"])["id"],
        "allocated_gpus": world,
        "output_denominator_gpus": world,
        "requests": scores_input,
    }
    return {
        "workload": workload,
        "world_size": world,
        "engine_ids": engine_ids,
        "client_trace": trace,
        "scores": {key: score(trace, key) for key in ("inferencex", "mlperf-server")},
        "token_chunks": raw,
    }


def tokenize_plan(plan, port, max_len, *, model=glm_model):
    rows = []
    for source in plan["requests"]:
        r = dict(source)
        if "text" in r:
            if "prompt_ids" in r or not isinstance(r["text"], str):
                raise ValueError("expected one text prompt or its token IDs")
            conn = HTTPConnection("127.0.0.1", port, timeout=180)
            try:
                body = json.dumps(
                    {
                        "model": model.MODEL,
                        "prompt": r.pop("text"),
                        "add_special_tokens": False,
                    }
                )
                conn.request(
                    "POST", "/tokenize", body, {"Content-Type": "application/json"}
                )
                response = conn.getresponse()
                if response.status != 200:
                    raise ValueError(f"tokenize returned HTTP {response.status}")
                r["prompt_ids"] = json.load(response)["tokens"]
            finally:
                conn.close()
        rows.append(r)
    result = {"requests": rows}
    check_plan(result, max_len, vocab_size=model.text_config()["vocab_size"])
    return result


def main(model=glm_model, family="glm"):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    capture = sub.add_parser("client")
    capture.add_argument("--port", type=int, default=8000)
    capture.add_argument("--world-size", type=int, choices=(4, 8), required=True)
    capture.add_argument("--max-len", type=int, default=4096)
    capture.add_argument(
        "--plan",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "config"
        / f"{family}-text-plan.json",
    )
    merge = sub.add_parser("join")
    merge.add_argument("--client", type=Path, required=True)
    merge.add_argument("--journal", type=Path, required=True)
    for cmd in (capture, merge):
        cmd.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.cmd == "join":
        rows = [json.loads(row) for row in a.journal.read_text().splitlines()]
        result = join(json.loads(a.client.read_text()), rows, model=model)
    else:
        plan = tokenize_plan(
            json.loads(a.plan.read_text()), a.port, a.max_len, model=model
        )
        raw = collect_workload(a.port, plan, family + uuid4().hex, model=model.MODEL)
        result = client_report(raw, plan, a.world_size, model=model)
        sid_key = f"UNI3SIM_{family.upper()}_SESSION_ID"
        if family in ("ds41", "qwen4") and sid_key in os.environ:
            result["session_id"] = os.environ[sid_key]
            if os.environ.get("UNI3SIM_PHASECAL") == "1" or os.environ.get("UNI3SIM_RANK_SESSION") == "1":
                from .phasecal_clock import clock_domain
                result["clock_domain"] = clock_domain(result["session_id"])
            result["workload"]["session_id"] = result["session_id"]
            result["workload"]["speculative_tokens"] = int(os.environ.get("UNI3SIM_DS41_K", 0)) if family == "ds41" else 0
    save_new(a.out, result)


if __name__ == "__main__":
    main()
