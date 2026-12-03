"""Join synchronous DSpark verification outcomes and pair independent service sessions."""

import argparse
import json
from pathlib import Path

from scripts.measure_collectives import save_new

from .calibration import METRICS
from .ds41_model import MODEL, REVISION, text_config
from .metrics import integer, score
from .text_replay import digest


def read(path):
    return json.loads(Path(path).read_text())


def _ids(values):
    if not isinstance(values, list) or any(
        type(x) is not int or not 0 <= x < text_config()["vocab_size"] for x in values
    ):
        raise ValueError("invalid journal token IDs")
    return values


def _join_drafter(meta, events, raw_drafts):
    if not raw_drafts or raw_drafts[0] != meta:
        raise ValueError("drafter and scheduler session headers differ")
    anchors = {
        (e["native_batch"], e["id"]): (rid, e["kv_after"])
        for rid, rounds in events.items()
        for e in rounds
    }
    request_ids = {wire for _, wire in anchors}
    produced = {rid: {} for rid in events}
    seen = set()
    for entry in raw_drafts[1:]:
        if entry["kind"] != "draft":
            raise ValueError("unexpected raw draft record")
        key = (integer(entry["after_batch"], "drafter batch", 1), entry["id"])
        if key[1] not in request_ids:
            continue
        if key not in anchors:
            raise ValueError("draft has no matching target batch")
        rid, cursor = anchors[key]
        if key in seen:
            raise ValueError("duplicate draft callback")
        seen.add(key)
        disposition = entry.get("disposition", "next_verify")
        if disposition not in {"partial_prefill", "next_verify", "terminal"}:
            raise ValueError("unknown draft callback disposition")
        if disposition == "partial_prefill":
            continue
        ids = entry["drafted_ids"]
        valid = _without_padding(ids)
        produced[rid][str(cursor)] = _ids(valid)
    for rid, rounds in events.items():
        for event in rounds:
            delivered = produced[rid].get(str(event["before"]), [])
            proposal = event["proposed_ids"]
            if (
                delivered[: len(proposal)] != proposal
                or _without_padding(event.get("drafted_ids", delivered)) != delivered
            ):
                raise ValueError("draft callback does not match verifier input")
    return produced


def _without_padding(ids):
    if -1 not in ids:
        return ids
    end = ids.index(-1)
    if any(value != -1 for value in ids[end:]):
        raise ValueError("noncontiguous native drafter padding")
    return ids[:end]


def join_on(client, journal, k, raw_drafts=None):
    """Reconcile raw verifier decisions, engine stop trimming and client output."""
    meta, *batches = journal
    workload = client["workload"]
    session = client.get("session_id")
    identity = (MODEL, REVISION, client["world_size"], session, k)
    if (
        not session
        or not 1 <= k <= text_config()["dspark_block_size"]
        or meta.get("kind") != "meta"
        or workload["session_id"] != session
        or (workload["model"], workload["revision"], workload["speculative_tokens"])
        != (MODEL, REVISION, k)
        or tuple(
            meta.get(a)
            for a in ("model", "revision", "world_size", "session_id", "dspark_k")
        )
        != identity
    ):
        raise ValueError("invalid DSpark mode, session or model identity")
    requests = {r["id"]: r for r in workload["requests"]}
    wires = client["engine_ids"]
    if (
        len(requests) != len(workload["requests"])
        or set(wires) != set(requests)
        or len(set(wires.values())) != len(wires)
    ):
        raise ValueError("request identity mismatch")
    emitted = {rid: [] for rid in requests}
    cursor = dict.fromkeys(requests, 0)
    drafts = {rid: [] for rid in requests}
    events = {rid: [] for rid in requests}
    steps = []
    for batch_number, batch in enumerate(batches, 1):
        if batch["kind"] != "batch" or not batch["members"]:
            raise ValueError("unexpected or empty native scheduler batch")
        selected = []
        for m in batch["members"]:
            matched = [
                rid
                for rid, wire in wires.items()
                if m["id"] == wire or m["id"].startswith(wire + "-")
            ]
            if not matched:
                continue  # isolated startup traffic may precede the measured requests
            if len(matched) != 1 or any(row["id"] == matched[0] for row in selected):
                raise ValueError("ambiguous or repeated request in scheduler batch")
            rid = matched[0]
            r = requests[rid]
            before = integer(m["before"], "KV cursor")
            count = integer(m["scheduled"], "verification inputs", 1)
            proposal, raw, committed = (
                _ids(m[key])
                for key in ("proposed_ids", "raw_sampled_ids", "committed_ids")
            )
            remaining = len(r["output_ids"]) - len(emitted[rid])
            if before != cursor[rid] or remaining <= 0 or len(proposal) > k:
                raise ValueError(
                    "invalid request cursor, completed request or proposal width"
                )
            prefill = before < len(r["prompt_ids"])
            if prefill:
                end = before + count
                if (
                    proposal
                    or end > len(r["prompt_ids"])
                    or len(raw) != int(end == len(r["prompt_ids"]))
                ):
                    raise ValueError(
                        "inconsistent prefill sample or crossed prefill boundary"
                    )
                accepted = 0
            else:
                accepted = len(raw) - 1
                if (
                    count != len(proposal) + 1
                    or not 0 <= accepted <= len(proposal)
                    or raw[:-1] != proposal[:accepted]
                ):
                    raise ValueError(
                        "native verifier prefix or scheduled width differs"
                    )
                drafts[rid].append(
                    {
                        "proposed_ids": proposal,
                        "accepted_count": accepted,
                        "sampled_id": raw[-1],
                    }
                )
            discarded = len(proposal) - accepted + len(raw) - len(committed)
            if (
                committed != raw[:remaining]
                or integer(m["kv_after"], "native post-update KV cursor")
                != before + count - discarded
            ):
                raise ValueError("native KV rollback or final committed tokens differ")
            emitted[rid].extend(committed)
            cursor[rid] = m["kv_after"]
            events[rid].append(
                dict(
                    m,
                    step=len(steps),
                    native_batch=batch_number,
                    phase="prefill" if prefill else "decode",
                    accepted_ids=proposal[:accepted],
                    first_rejected_id=proposal[accepted]
                    if accepted < len(proposal)
                    else None,
                    discarded_suffix_ids=proposal[accepted + 1 :],
                    replacement_id=raw[-1] if accepted < len(proposal) else None,
                    bonus_id=raw[-1]
                    if proposal and accepted == len(proposal)
                    else None,
                )
            )
            selected.append({"id": rid, "before": before, "scheduled": count})
        if selected:
            if len(selected) != len(batch["members"]):
                raise ValueError("untracked request shares measured batch")
            steps.append({"members": selected})
    if not steps or any(emitted[rid] != r["output_ids"] for rid, r in requests.items()):
        raise ValueError("scheduler commits do not reproduce client token stream")
    return dict(
        workload,
        source_kind="external_schedule",
        world_size=client["world_size"],
        steps=steps,
        drafts=drafts,
        request_events=events,
        **(
            {"drafter_after": _join_drafter(meta, events, raw_drafts)}
            if raw_drafts is not None
            else {}
        ),
    )


def pair_traces(off, on):
    """Use planned arrivals for both replays; retain each arm's measured issue jitter and outputs."""
    for arm in (off, on):
        if (
            (arm["model"], arm["revision"], arm["modality"])
            != (MODEL, REVISION, "text")
            or arm["world_size"] != on["world_size"]
            or arm["source_kind"] != "external_schedule"
        ):
            raise ValueError("incompatible model, TP, modality or schedule source")
    if (
        off["speculative_tokens"] != 0
        or not 1 <= on["speculative_tokens"] <= 5
        or not off.get("session_id")
        or not on.get("session_id")
        or off["session_id"] == on["session_id"]
    ):
        raise ValueError("expected independent off and on sessions")

    def cohort(trace):
        return [
            (r["id"], r["scheduled_at_ns"], r["prompt_ids"]) for r in trace["requests"]
        ]

    if cohort(off) != cohort(on):
        raise ValueError("tokenized prompts or planned arrival cohort differs")
    requests = []
    for a, b in zip(off["requests"], on["requests"], strict=True):
        requests.append(
            {
                "id": b["id"],
                "at_ns": b["scheduled_at_ns"],
                "prompt_ids": b["prompt_ids"],
                "output_ids": b["output_ids"],
                "off_output_ids": a["output_ids"],
                "max_output_tokens": b.get("max_output_tokens", len(b["output_ids"])),
            }
        )
    return {
        "schema": 1,
        "model": MODEL,
        "revision": REVISION,
        "modality": "text",
        "source_kind": "external_schedule",
        "world_size": on["world_size"],
        "speculative_tokens": on["speculative_tokens"],
        "requests": requests,
        "drafts": on["drafts"],
        **({"drafter_after": on["drafter_after"]} if "drafter_after" in on else {}),
        "schedules": {"off": off["steps"], "on": on["steps"]},
        "session_ids": {"off": off["session_id"], "on": on["session_id"]},
        "planned_arrival_sha256": digest(cohort(on)),
        "observed_issue_ns": {
            name: {r["id"]: r["at_ns"] for r in arm["requests"]}
            for name, arm in (("off", off), ("on", on))
        },
    }


def _session(directory, mode):
    s, manifest, client, plan = (
        read(directory / name)
        for name in ("session.json", "server.json", "client.json", "plan.json")
    )
    w = client["workload"]
    trace = client["client_trace"]
    if (
        not s["completed"]
        or s["mode"] != mode
        or s["scheduler_observed"] != (mode == "observed")
        or s["session_id"] != client["session_id"]
        or w["session_id"] != s["session_id"]
        or s["dspark_k"] != w["speculative_tokens"]
        or manifest.get("dspark_k", 0) != s["dspark_k"]
        or (w["model"], w["revision"], w["modality"]) != (MODEL, REVISION, "text")
        or client["world_size"] != s["world_size"]
        or trace["endpoint"] != "client"
        or trace["allocated_gpus"] != s["world_size"]
        or trace["output_denominator_gpus"] != s["world_size"]
        or s["source_kind"] != manifest["source_kind"]
        or (
            manifest["source_kind"] == "launch_manifest"
            and bool(manifest.get("hardware"))
        )
        != s["hardware_run_performed"]
    ):
        raise ValueError("client, native manifest and session contracts differ")
    prompts = [(r["id"], r["scheduled_at_ns"], r["prompt_ids"]) for r in w["requests"]]
    if len(prompts) != len(plan["requests"]):
        raise ValueError("client and planned request counts differ")
    samples = {r["id"]: r for r in trace["requests"]}
    for p, r in zip(plan["requests"], w["requests"], strict=True):
        sample = samples[r["id"]]
        if (
            (p["id"], p["at_ns"], p["output_tokens"])
            != (r["id"], r["scheduled_at_ns"], len(r["output_ids"]))
            or sample["status"] != "ok"
            or sample["input_tokens"] != len(r["prompt_ids"])
            or sum(n for _, n in sample["chunks"]) != len(r["output_ids"])
            or sample["issue_ns"] - trace["window_start_ns"] != r["at_ns"]
            or sample["scheduled_ns"] - trace["window_start_ns"] != r["scheduled_at_ns"]
        ):
            raise ValueError(
                "inconsistent client clocks, output counts or planned requests"
            )
    identity = (
        s["target"],
        s["world_size"],
        s["budget"],
        s["cap"],
        s["max_len"],
        manifest["engram_placement"],
        manifest["prefill_policy"],
        manifest.get("hardware"),
        manifest.get("vllm_version"),
        s["source_kind"],
        digest(plan),
        digest(prompts),
    )
    observed = None
    if mode == "observed":
        observed = read(directory / "trace.json")
        if (
            observed["session_id"] != s["session_id"]
            or observed["requests"] != w["requests"]
            or observed["world_size"] != s["world_size"]
            or observed["speculative_tokens"] != s["dspark_k"]
        ):
            raise ValueError("observed trace and client session differ")
    elif (directory / "scheduler.jsonl").exists():
        raise ValueError("control session contains a scheduler journal")
    return (
        s,
        identity,
        observed,
        {p: score(trace, p) for p in ("inferencex", "mlperf-server")},
    )


def _errors(predicted, reference):
    result = {}
    for field in (*METRICS, "output_tok_s_per_allocated_gpu"):
        p, r = predicted[field], reference[field]
        delta = p - r if p is not None and r is not None else None
        result[field] = {
            "signed": delta,
            "percent": 100 * delta / r if r and delta is not None else None,
        }
    return result


def compare_sessions(off_dir, on_dir, off_control, on_control, out, rates=None):
    from .dspark_replay import compare

    off, on = (_session(path, "observed") for path in (off_dir, on_dir))
    controls = {
        mode: _session(path, "control")
        for mode, path in (("off", off_control), ("on", on_control))
        if path
    }
    if len(controls) == 1:
        raise ValueError("both control sessions are required for paired controls")
    records = [off, on, *controls.values()]
    if len({s[0]["session_id"] for s in records}) != len(records) or any(
        s[1] != off[1] for s in records
    ):
        raise ValueError(
            "sessions must be independent with matching hardware, placement, budgets and arrival plan"
        )
    paired = pair_traces(off[2], on[2])
    meta = on[0]
    placement = on[1][5]
    prediction = compare(
        paired,
        world=meta["world_size"],
        budget=meta["budget"],
        cap=meta["cap"],
        engram_placement=placement,
        rates=rates,
    )
    client_errors, observer_effect = {}, {}
    for arm, s in (("off", off), ("on", on)):
        client_errors[arm] = {
            mode: {
                p: _errors(prediction[arm][mode]["scores"][p], ref)
                for p, ref in s[3].items()
            }
            for mode in ("fixed", "free")
        }
        if arm in controls:
            c = controls[arm]
            if c[0]["dspark_k"] != s[0]["dspark_k"]:
                raise ValueError("incorrect speculative width in control arm")
            observer_effect[arm] = {p: _errors(s[3][p], ref) for p, ref in c[3].items()}
    source = meta["hardware_run_performed"]
    actual = {arm: s[3] for arm, s in (("off", off), ("on", on))}
    report = {
        "model": MODEL,
        "revision": REVISION,
        "world_size": meta["world_size"],
        "dspark_k": meta["dspark_k"],
        "observed_input_kind": "gpu_service" if source else "cpu_loopback",
        "hardware_run_performed": source,
        "timing_source": prediction["timing_source"],
        "planned_arrival_sha256": paired["planned_arrival_sha256"],
        "session_ids": {
            f"{a}-{s[0]['mode']}": s[0]["session_id"]
            for a, s in [("on", on), ("off", off), *controls.items()]
        },
        "matched_output_requests": sum(
            r["output_ids"] == r["off_output_ids"] for r in paired["requests"]
        ),
        "observed_client_scores": actual,
        "control_client_scores": {a: s[3] for a, s in controls.items()},
        "observed_on_minus_off": {
            p: _errors(a, actual["off"][p]) for p, a in actual["on"].items()
        },
        "client_errors": client_errors,
        "observer_effect": observer_effect,
    }
    out.mkdir(parents=True, exist_ok=False)
    for name, data in (
        ("trace", paired),
        ("replay", prediction),
        ("comparison", report),
    ):
        save_new(out / (name + ".json"), data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rates",
        type=Path,
        help="Independent rate assumptions used to reprice the same sessions",
    )
    for name in ("off", "on", "off-control", "on-control", "out"):
        parser.add_argument(
            "--" + name, type=Path, required=name in ("off", "on", "out")
        )
    a = parser.parse_args()
    compare_sessions(
        a.off,
        a.on,
        a.off_control,
        a.on_control,
        a.out,
        read(a.rates) if a.rates else None,
    )


if __name__ == "__main__":
    main()
