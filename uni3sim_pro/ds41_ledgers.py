"""Join independent DeepSeek 1017 text router and Engram observations to a fixed scheduler trace."""

import argparse
import hashlib
import json
from pathlib import Path

from scripts.measure_collectives import save_new

from .ds41_cli import check_input
from .ds41_model import MODEL, REVISION, engram_bucket_layout, text_config
from .metrics import integer
from .text_replay import digest, fixed_schedule, request_hashes

SOURCES = {"routes": "external_router_export", "engram": "external_engram_export"}


def _header(trace, target, meta, requests):
    expected = {
        "kind": "meta",
        "schema": 1,
        "source_kind": SOURCES[target],
        "model": MODEL,
        "revision": REVISION,
        "world_size": trace["world_size"],
        "modality": "text",
        "speculative_tokens": 0,
        "request_hashes": request_hashes(requests.values()),
        "workload_sha256": digest(trace["requests"]),
        "schedule_sha256": digest(trace["steps"]),
    }
    if not isinstance(meta, dict) or any(
        meta.get(k) != v or type(meta.get(k)) is not type(v)
        for k, v in expected.items()
    ):
        raise ValueError(
            "journal metadata differs from model, cohort, schedule or export kind"
        )
    session = meta.get("session_id")
    if not isinstance(session, str) or not session.strip():
        raise ValueError("journal must name its acquisition session")
    policy = meta.get("prefill_policy")
    if policy not in ("reference", "ced_bounded"):
        raise ValueError("expected the observed prefill policy")
    if trace.get("session_id", session) != session or any(
        p["session_id"] != session or p["prefill_policy"] != policy
        for p in trace.get("ledger_provenance", {}).values()
    ):
        raise ValueError("journal acquisition session or prefill policy differs")
    if target == "engram" and meta.get("address_space") not in (
        "layer_global",
        "bucket_local",
    ):
        raise ValueError("Engram rows require layer_global or bucket_local addresses")
    return {
        k: meta[k] for k in (*expected, "session_id", "prefill_policy") if k != "kind"
    }


def _row_ids(row, layer, address_space):
    sizes, offsets, _ = engram_bucket_layout(layer)
    ids = row.get("row_ids")
    if (
        not isinstance(ids, list)
        or len(ids) != len(sizes)
        or any(type(i) is not int for i in ids)
    ):
        raise ValueError("expected 24 ordered Engram head/ngram row IDs")
    local = (
        [i - o for i, o in zip(ids, offsets, strict=True)]
        if address_space == "layer_global"
        else ids
    )
    if any(not 0 <= i < n for i, n in zip(local, sizes, strict=True)):
        raise ValueError("Engram row lies outside its layer and head/ngram bucket")
    return local


def import_journal(trace, target, rows):
    if target not in SOURCES or target in trace:
        raise ValueError("expected a new routes or engram ledger")
    if (
        trace.get("source_kind") != "external_schedule"
        or type(trace.get("world_size")) is not int
        or trace["world_size"] not in (4, 8)
    ):
        raise ValueError("expected a joined external TP4/TP8 fixed schedule")
    requests = check_input(trace, fixed=True)
    c = text_config()
    fixed_schedule(
        trace["steps"],
        requests,
        c["max_position_embeddings"] * len(requests),
        len(requests),
    )
    stream = iter(rows)
    meta = next(stream, None)
    provenance = _header(trace, target, meta, requests)
    ends = {
        k: len(r["prompt_ids"]) + len(r["output_ids"]) - 1 for k, r in requests.items()
    }
    start = {
        k: max(0, len(r["prompt_ids"]) - c["sliding_window"])
        if meta["prefill_policy"] == "ced_bounded"
        else 0
        for k, r in requests.items()
    }
    split = c["candidate_source_layer_id"]
    layers = c["num_hidden_layers"]
    engram_layers = c["engram_layer_ids"]
    expected = sum(ends.values()) * layers - sum(start.values()) * (layers - split)
    if target == "engram":
        expected = sum(ends.values()) * len(engram_layers)
        provenance["address_space"] = meta["address_space"]
    ledgers = {k: {} for k in requests}
    records = 0
    for row in stream:
        if not isinstance(row, dict):
            raise TypeError("expected a journal row object")
        rid = row.get("request_id")
        position = integer(row.get("position"), "absolute processed input position")
        layer = integer(row.get("layer"), "backbone layer")
        if not isinstance(rid, str) or rid not in ends or position >= ends[rid]:
            raise ValueError(
                "journal row outside observed request or processed token positions"
            )
        if target == "routes":
            if layer >= (split if position < start[rid] else layers):
                raise ValueError("router row lies outside the executed backbone layers")
            ids = row.get("expert_ids")
            if (
                not isinstance(ids, list)
                or len(ids) != c["num_experts_per_tok"]
                or any(
                    type(i) is not int or not 0 <= i < c["n_routed_experts"]
                    for i in ids
                )
                or len(set(ids)) != len(ids)
            ):
                raise ValueError("invalid observed top-k expert IDs")
        else:
            if layer not in engram_layers:
                raise ValueError("unexpected Engram layer")
            ids = _row_ids(row, layer, meta["address_space"])
        selected = ledgers[rid].setdefault(str(position), {})
        if str(layer) in selected:
            raise ValueError(
                f"duplicate {target} row at {rid!r}, position {position}, layer {layer}"
            )
        selected[str(layer)] = ids
        records += 1
    if records != expected:
        raise ValueError(
            f"incomplete {target} journal: expected {expected} rows, received {records}"
        )
    return {
        **trace,
        target: ledgers,
        "ledger_provenance": {
            **trace.get("ledger_provenance", {}),
            target: {
                **provenance,
                "record_count": records,
                "ledger_sha256": digest(ledgers),
            },
        },
    }


def _read_rows(source, checksum):
    for line in source:
        checksum.update(line)
        yield json.loads(line)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument(
        "--routes", type=Path, help="independent text backbone router JSONL"
    )
    parser.add_argument("--engram", type=Path, help="independent Engram access JSONL")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if not (args.routes or args.engram):
        parser.error("supply at least one routes or Engram journal")
    try:
        trace = json.loads(args.trace.read_bytes())
        for target in SOURCES:
            path = getattr(args, target)
            if path is None:
                continue
            checksum = hashlib.sha256()
            with path.open("rb") as source:
                trace = import_journal(trace, target, _read_rows(source, checksum))
            trace["ledger_provenance"][target]["journal_sha256"] = checksum.hexdigest()
        save_new(args.out, trace)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.exit(1, f"DeepSeek journal import: {exc}\n")


if __name__ == "__main__":
    main()
