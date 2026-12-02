"""Import an independently exported GLM top-k router journal into a fixed schedule."""

import argparse
import hashlib
import json
from pathlib import Path

from scripts.measure_collectives import save_new

from .glm_cli import check_input, digest, fixed_schedule
from .glm_model import MODEL, REVISION, text_config, validate_experts
from .metrics import integer


def request_hashes(requests):
    """Canonical UTF-8 compact JSON token arrays; hash inputs and full outputs independently."""
    return {
        r["id"]: {
            "prompt_sha256": digest(r["prompt_ids"]),
            "output_sha256": digest(r["output_ids"]),
        }
        for r in requests
    }


def import_journal(trace, rows):
    if trace.get("source_kind") != "external_schedule" or trace.get(
        "world_size"
    ) not in (4, 8):
        raise ValueError(
            "expected a joined external scheduler trace with a recorded TP"
        )
    if "routes" in trace:
        raise ValueError("trace already has a routing ledger")
    requests = check_input(trace, fixed=True)
    cfg = text_config()
    fixed_schedule(
        trace["steps"],
        requests,
        cfg["max_position_embeddings"] * len(requests),
        len(requests),
    )
    it = iter(rows)
    meta = next(it, None)
    required = {
        "kind": "meta",
        "schema": 1,
        "source_kind": "external_router_export",
        "model": MODEL,
        "revision": REVISION,
        "world_size": trace["world_size"],
    }
    if (
        not isinstance(meta, dict)
        or type(meta.get("schema")) is not int
        or type(meta.get("world_size")) is not int
        or any(meta.get(k) != v for k, v in required.items())
        or not isinstance(meta.get("session_id"), str)
        or not meta["session_id"].strip()
    ):
        raise ValueError(
            "route journal header differs from the pinned model or world size, or lacks session_id"
        )
    hashes = request_hashes(requests.values())
    if meta.get("request_hashes") != hashes:
        raise ValueError("route source request IDs or prompt/output hashes differ")
    # The last generated token is returned but never processed as an input.
    counts = {
        k: len(r["prompt_ids"]) + len(r["output_ids"]) - 1 for k, r in requests.items()
    }
    layers = {i for i, kind in enumerate(cfg["mlp_layer_types"]) if kind == "sparse"}
    routes = {k: {} for k in requests}
    records = 0
    for row in it:
        if not isinstance(row, dict):
            raise TypeError("expected expert routing row")
        key = row.get("request_id")
        pos = integer(row.get("position"), "token position")
        layer = integer(row.get("layer"), "layer")
        if (
            not isinstance(key, str)
            or key not in counts
            or pos >= counts[key]
            or layer not in layers
        ):
            raise ValueError("unexpected router request, token or layer")
        ids = row.get("expert_ids")
        validate_experts(ids, cfg["n_routed_experts"], cfg["num_experts_per_tok"])
        bucket = routes[key].setdefault(str(pos), {})
        if str(layer) in bucket:
            raise ValueError(
                f"duplicate routing row for {key} at token {pos}, layer {layer}"
            )
        bucket[str(layer)] = ids
        records += 1
    expected = sum(counts.values()) * len(layers)
    if records != expected:
        raise ValueError(
            f"incomplete routing journal: expected {expected} distinct rows, received {records}"
        )
    provenance = {
        k: meta[k]
        for k in (
            "source_kind",
            "session_id",
            "world_size",
            "model",
            "revision",
            "request_hashes",
        )
    }
    return dict(
        trace, routes=routes, routing_provenance=dict(provenance, record_count=records)
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--trace", type=Path, required=True, help="joined external GLM scheduler trace"
    )
    p.add_argument(
        "--journal",
        type=Path,
        required=True,
        help="independent export, one JSON record per line",
    )
    p.add_argument("--out", type=Path, required=True, help="new replay input")
    a = p.parse_args(argv)
    checksum = hashlib.sha256()
    try:
        with a.journal.open("rb") as source:

            def records():
                for line in source:
                    checksum.update(line)
                    yield json.loads(line)

            result = import_journal(json.loads(a.trace.read_bytes()), records())
        result["routing_provenance"]["journal_sha256"] = checksum.hexdigest()
        save_new(a.out, result)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        p.exit(1, f"GLM route import: {exc}\n")


if __name__ == "__main__":
    main()
