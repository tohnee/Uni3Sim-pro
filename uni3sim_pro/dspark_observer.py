"""Observe the synchronous vLLM 0.34 scheduler on either side of update_from_output."""

from dataclasses import dataclass


@dataclass
class Pending:
    request: object
    original_outputs: int
    member: dict


def capture_before(schedule, output, requests, drafts):
    """Copy mutable runner arrays before vLLM clips them at EOS or max_tokens."""
    cached = schedule.scheduled_cached_reqs
    if schedule.preempted_req_ids or getattr(cached, "resumed_req_ids", ()):
        raise ValueError("preempted or resumed DSpark request in synchronous capture")
    positions = dict(zip(cached.req_ids, cached.num_computed_tokens, strict=True))
    positions.update(
        (r.req_id, r.num_computed_tokens) for r in schedule.scheduled_new_reqs
    )
    workers = {key: i for i, key in enumerate(output.req_ids)}
    saved = []
    for key, scheduled in schedule.num_scheduled_tokens.items():
        req = requests[key]
        before = positions[key]
        if req.num_computed_tokens != before + scheduled:
            raise ValueError(
                "in-flight KV extent differs from current synchronous batch"
            )
        proposed = list(schedule.scheduled_spec_decode_tokens.get(key, ()))
        drafted = list(drafts.pop(key, ()))
        if drafted[: len(proposed)] != proposed or any(i < 0 for i in proposed):
            raise ValueError("scheduled draft differs from the native drafter output")
        raw = (
            list(output.sampled_token_ids[workers[key]])
            if output.sampled_token_ids
            else []
        )
        if (
            len(raw) > len(proposed) + 1
            or raw[:-1] != proposed[: max(0, len(raw) - 1)]
            or any(i < 0 for i in raw)
            or (proposed and not raw)
        ):
            raise ValueError("invalid native verifier output or accepted prefix")
        member = {
            "id": key,
            "before": before,
            "scheduled": scheduled,
            "drafted_ids": drafted,
            "proposed_ids": proposed,
            "raw_sampled_ids": raw,
        }
        saved.append(Pending(req, len(req.output_token_ids), member))
    return saved


def finish_batch(pending):
    """Use retained request references, including requests freed by the parent method."""
    members = []
    for p in pending:
        row = p.member
        raw = row["raw_sampled_ids"]
        committed = list(p.request.output_token_ids[p.original_outputs :])
        if committed != raw[: len(committed)]:
            raise ValueError("committed tokens differ from sampled prefix")
        cutoff = len(raw) - len(committed)
        discarded = len(row["proposed_ids"]) - max(len(raw) - 1, 0)
        logical_end = row["before"] + row["scheduled"] - discarded - cutoff
        if p.request.num_computed_tokens != logical_end:
            raise ValueError(
                "observed logical KV position disagrees with verifier rollback"
            )
        members.append(
            dict(row, committed_ids=committed, kv_after=p.request.num_computed_tokens)
        )
    return {"kind": "batch", "members": members}
