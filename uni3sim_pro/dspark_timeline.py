"""Align verified commits, host boundaries, rank-local CUDA intervals and received SSE frames."""

import argparse
import json
from pathlib import Path

from .ds41_model import MODEL, REVISION, text_config
from .dspark_pair import _join_drafter
from .metrics import integer

PHASES = ("target", "verify", "draft")


def _read(path):
    return json.loads(path.read_text())


def _rows(path):
    if not path.is_file():
        raise ValueError(f"missing timing journal {path.name}")
    return [json.loads(line) for line in path.read_text().splitlines()]


def _tokens(ids):
    if not isinstance(ids, list) or any(
        type(x) is not int or x < 0 or x >= text_config()["vocab_size"] for x in ids
    ):
        raise ValueError("invalid token ID array")
    return ids


def _signature(row):
    members = [
        (
            m["id"],
            integer(m["before"], "KV position"),
            integer(m["scheduled"], "target width", 1),
        )
        for m in row["members"]
    ]
    if not members or len({rid for rid, _, _ in members}) != len(members):
        raise ValueError("duplicate or missing batch members")
    return sorted(members)


def _batch_map(rows, sid, domain, tp, source):
    result = {}
    for row in rows:
        i = integer(row["batch"], "native batch", 1)
        if i != len(result) + 1:
            raise ValueError("duplicate, missing or reordered native batch")
        if (
            row["session_id"],
            row["clock_domain"],
            row["world_size"],
            row["source_kind"],
        ) != (sid, domain, tp, source):
            raise ValueError(
                "timing session, clock domain, source or world size differs"
            )
        result[i] = row
    if not result:
        raise ValueError("empty timing journal")
    return result


def _rank_streams(folder, sched, sid, domain, tp, hardware, manifest):
    expected = [folder / f"phases-rank-{rank}.jsonl" for rank in range(tp)]
    if set(expected) != set(folder.glob("phases-rank-*.jsonl")):
        raise ValueError("missing or unexpected rank file")
    rank_ids = set()
    streams = []
    source = "cuda_events" if hardware else "synthetic_worker"
    devices = manifest.get("hardware", {}).get("devices", [])
    if hardware and len(devices) != tp:
        raise ValueError("missing rank device inventory")
    for rank, path in enumerate(expected):
        rr = _batch_map(_rows(path), sid, domain, tp, source)
        if rr.keys() != sched.keys():
            raise ValueError("rank coverage differs from scheduler batch sequence")
        device = rr[1]["device_uuid"]
        if (
            not device
            or device in rank_ids
            or (hardware and device != devices[rank]["uuid"])
        ):
            raise ValueError("duplicate UUID or incorrect per-rank device")
        rank_ids.add(device)
        for i, row in rr.items():
            if (
                row["rank"] != rank
                or row["device_uuid"] != device
                or _signature(row) != _signature(sched[i])
            ):
                raise ValueError(
                    "rank, device or request/position differs from native batch"
                )
        streams.append(rr)
    return streams


def _phase_stats(workers, start):
    ranks = []
    for r in workers:
        bounds = r["phase_host_bounds"]
        durations = {p: integer(r[p + "_ns"], p + " interval") for p in PHASES}
        if not {"target", "verify"} <= bounds.keys() <= set(PHASES) or (
            "draft" not in bounds and durations["draft"]
        ):
            raise ValueError("incomplete worker phase boundaries")
        previous = start
        for phase in PHASES:
            if phase in bounds:
                a, b = bounds[phase]
                if (
                    not previous
                    <= integer(a, "phase enter")
                    <= integer(b, "phase exit")
                ):
                    raise ValueError("out of order worker phase boundaries")
                previous = b
        if (
            "device_complete_observed_ns" in r
            and integer(
                r["device_complete_observed_ns"], "device completion upper bound"
            )
            < previous
        ):
            raise ValueError(
                "device completion observation predates the last CUDA event enqueue"
            )
        ranks.append({**r, "phase_ns": durations, "sum_ns": sum(durations.values())})
    crit = max(ranks, key=lambda r: r["sum_ns"])
    return {
        "rank_times": ranks,
        "critical_gpu_ns": crit["sum_ns"],
        "critical_rank": crit["rank"],
        "critical_phase_ns": crit["phase_ns"],
        **{p + "_ns": max(r["phase_ns"][p] for r in ranks) for p in PHASES},
    }


def _client_rows(client):
    requests = client["workload"]["requests"]
    wire = client["engine_ids"]
    samples = {r["id"]: r for r in client["client_trace"]["requests"]}
    raw = {r["id"]: r for r in client["token_chunks"]["requests"]}
    wanted = {r["id"] for r in requests}
    if (
        len(wanted) != len(requests)
        or set(wire) != wanted
        or set(wire.values()) != set(raw)
        or len(set(wire.values())) != len(wire)
        or len(raw) != len(client["token_chunks"]["requests"])
        or set(samples) != wanted
        or len(samples) != len(client["client_trace"]["requests"])
    ):
        raise ValueError("client request identity or wire IDs differ")
    result = {}
    for req in requests:
        rid = req["id"]
        record = raw[wire[rid]]
        sample = samples[rid]
        stream = record["chunks"]
        if sample["chunks"] != [[t, len(ids)] for t, ids in stream] or not stream:
            raise ValueError("SSE frame count or timestamps differ from client report")
        issue = integer(record["issue_ns"], "issue")
        done = integer(record["complete_ns"], "completion")
        if (sample["complete_ns"], sample["issue_ns"]) != (done, issue):
            raise ValueError("raw client clock limits differ from scored client trace")
        outputs = _tokens(req["output_ids"])
        packets = []
        pos = 0
        previous = issue
        for i, (at, ids) in enumerate(stream):
            end = pos + len(_tokens(ids))
            if (
                not ids
                or outputs[pos:end] != ids
                or not previous <= integer(at, "frame receipt") <= done
            ):
                raise ValueError("invalid client SSE token IDs or times")
            packets.append(
                {"index": i, "at_ns": at, "output_start": pos, "output_end": end}
            )
            previous, pos = at, end
        if pos != len(outputs) or pos != record["output_tokens"]:
            raise ValueError("token stream does not cover client output")
        result[rid] = {
            "packets": packets,
            "outputs": outputs,
            "prompt": len(req["prompt_ids"]),
            "issue_ns": issue,
        }
    return result


def _attach_packets(client_rows, requests):
    for rid, client in client_rows.items():
        packets = client["packets"]
        pos = index = 0
        for event in requests[rid]:
            tokens = event["committed_ids"]
            end = pos + len(tokens)
            if client["outputs"][pos:end] != tokens:
                raise ValueError("native commits differ from SSE token stream")
            spans = []
            while (
                index < len(packets) and packets[index]["output_start"] < end and tokens
            ):
                packet = packets[index]
                if packet["at_ns"] < event["update_end_ns"]:
                    raise ValueError("SSE packet precedes the associated commit")
                spans.append(
                    {
                        **packet,
                        "output_start": max(pos, packet["output_start"]),
                        "output_end": min(end, packet["output_end"]),
                    }
                )
                if packet["output_end"] > end:
                    break
                index += 1
            event.update(
                output_start=pos,
                output_end=end,
                packets=spans,
                first_packet_ns=spans[0]["at_ns"] if spans else None,
                last_packet_ns=spans[-1]["at_ns"] if spans else None,
            )
            pos = end
        if index != len(packets) or pos != len(client["outputs"]):
            raise ValueError("unmatched committed tokens or trailing SSE packet")


def _commit_member(m, rid, cursor, prompt, k):
    before, n, after = m["before"], m["scheduled"], integer(m["kv_after"], "KV cursor")
    proposed, raw, committed = (
        _tokens(m[key]) for key in ("proposed_ids", "raw_sampled_ids", "committed_ids")
    )
    if before != cursor or (len(proposed) > k) or committed != raw[: len(committed)]:
        raise ValueError("noncontiguous KV or invalid verified output")
    if before < prompt:
        if before + n > prompt or proposed or len(raw) != int(before + n == prompt):
            raise ValueError("invalid prefill span")
    elif (
        n != len(proposed) + 1
        or not raw
        or len(raw) > n
        or raw[:-1] != proposed[: len(raw) - 1]
    ):
        raise ValueError("verified draft prefix differs")
    rejected = len(proposed) - max(len(raw) - 1, 0)
    trimmed = len(raw) - len(committed)
    if after != before + n - rejected - trimmed:
        raise ValueError("KV rollback differs from verifier and stop clipping")
    return {
        **m,
        "id": rid,
        "native_id": m["id"],
        "rolled_back_positions": rejected + trimmed,
        "rejected_positions": rejected,
        "stop_trim_positions": trimmed,
    }


def _link_drafts(folder, requests, sid, tp, k):
    """A drafter call in batch B generates candidates consumed by a later target batch."""
    produced = {rid: {} for rid in requests}
    if k:
        raw = _rows(folder / "scheduler.drafts.jsonl")
        if not raw or tuple(
            raw[0].get(x)
            for x in (
                "kind",
                "session_id",
                "model",
                "revision",
                "world_size",
                "dspark_k",
            )
        ) != ("meta", sid, MODEL, REVISION, tp, k):
            raise ValueError("drafter journal belongs to a different session or arm")
        # The timing scheduler captures submitted IDs. Its truncated proposal
        # need not contain every candidate returned by the native drafter.
        events = {
            rid: [
                {
                    "id": r["native_id"],
                    "native_batch": r["batch"],
                    "kv_after": r["kv_after"],
                    "before": r["before"],
                    "proposed_ids": r["proposed_ids"],
                }
                for r in rounds
            ]
            for rid, rounds in requests.items()
        }
        produced = _join_drafter(raw[0], events, raw)
    for rid, rounds in requests.items():
        producer = None
        for r in rounds:
            draft = produced[rid].get(str(r["kv_after"]), [])
            r["drafted_after_ids"] = draft
            r["drafted_unverified_count"] = len(draft)
            r["proposal_producer_batch"] = None
            if r["proposed_ids"]:
                if producer is None or not producer["drafted_after_ids"]:
                    raise ValueError("draft proposal has no producer batch")
                r["proposal_producer_batch"] = producer["batch"]
                producer["drafted_unverified_count"] -= len(r["proposed_ids"])
            producer = r


def build_timeline(session_dir):
    folder = Path(session_dir)
    session, manifest, client = (
        _read(folder / name) for name in ("session.json", "server.json", "client.json")
    )
    tp = integer(session["world_size"], "world size", 1)
    sid = session["session_id"]
    domain = client.get("clock_domain")
    hardware = session["hardware_run_performed"]
    native_source = "launch_manifest" if hardware else "synthetic_fixture"
    if (
        not sid
        or not domain
        or session["mode"] != "observed"
        or not session["scheduler_observed"]
        or not session["completed"]
        or session["model"] != MODEL
        or tp != 8
        or client["session_id"] != sid
        or client["world_size"] != tp
        or session["source_kind"] != native_source
        or manifest["source_kind"] != native_source
        or manifest["engram_placement"] != "host"
        or client["workload"]["revision"] != REVISION
        or client["workload"]["model"] != MODEL
        or client["workload"]["session_id"] != sid
        or client["workload"]["modality"] != "text"
        or session["dspark_k"] != client["workload"]["speculative_tokens"]
        or manifest.get("dspark_k", 0) != session["dspark_k"]
    ):
        raise ValueError(
            "requires matching observed 1017 TP8 host Engram sessions with monotonic clock identity"
        )
    sched = _batch_map(
        _rows(folder / "phases-scheduler.jsonl"),
        sid,
        domain,
        tp,
        "native_scheduler" if hardware else "synthetic_scheduler",
    )
    streams = _rank_streams(folder, sched, sid, domain, tp, hardware, manifest)
    client_rows = _client_rows(client)
    wire = client["engine_ids"]
    cursor = dict.fromkeys(wire, 0)
    requests = {rid: [] for rid in wire}
    batches = []
    for i, s in sched.items():
        _signature(s)
        start, begin, end = (
            integer(s[key], key)
            for key in ("schedule_ns", "update_begin_ns", "update_end_ns")
        )
        if not start <= begin <= end:
            raise ValueError("invalid scheduler host time order")
        stats = _phase_stats([stream[i] for stream in streams], start)
        members = []
        for m in s["members"]:
            name = m["id"]
            matches = [
                rid for rid, w in wire.items() if name == w or name.startswith(w + "-")
            ]
            if not matches:
                continue  # isolated engine warm-up outside this client cohort
            if len(matches) != 1:
                raise ValueError("ambiguous scheduler request ID")
            rid = matches[0]
            if client_rows[rid]["issue_ns"] > start:
                raise ValueError("scheduler ran before client issued request")
            member = _commit_member(
                m, rid, cursor[rid], client_rows[rid]["prompt"], session["dspark_k"]
            )
            cursor[rid] = member["kv_after"]
            requests[rid].append({"batch": i, "update_end_ns": end, **member})
            members.append(member)
        if members:
            if len(members) != len(s["members"]):
                raise ValueError("untracked request in measured batch")
            batches.append(
                {
                    "batch": i,
                    "native_batch": i,
                    "schedule_ns": start,
                    "update_begin_ns": begin,
                    "update_end_ns": end,
                    "members": members,
                    **stats,
                }
            )
    _link_drafts(folder, requests, sid, tp, session["dspark_k"])
    _attach_packets(client_rows, requests)
    return {
        "schema": 1,
        "model": MODEL,
        "revision": REVISION,
        "session_id": sid,
        "world_size": tp,
        "target": session["target"],
        "clock_domain": domain,
        "dspark_k": session["dspark_k"],
        "source_kind": "observed_service" if hardware else "cpu_loopback",
        "hardware_run_performed": hardware,
        "batches": batches,
        "requests": requests,
    }


def main():
    from scripts.measure_collectives import save_new

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    save_new(args.out, build_timeline(args.session))


if __name__ == "__main__":
    main()
