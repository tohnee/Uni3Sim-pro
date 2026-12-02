"""Cross-chunk DeepSeek 1017 CPU mechanism evidence on one repeated-text trace."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from uni3sim_pro.ds41_model import MODEL, REVISION, EngramCache, step_work


def report():
    # Four consecutive inputs recur. First three positions of the first prefill chunk
    # use one or more pad IDs in their 4-grams; all other lookups have complete history.
    motif = [10, 20, 30, 40]
    req = {
        "id": "hot",
        "prompt_ids": (motif * 65)[:257],
        "output_ids": [20, 30, 40, 10],
    }
    chunks = [64, 128, 65]
    schedule = []
    pos = 0
    for size in chunks + [1] * 3:
        phase = "prefill" if pos < len(req["prompt_ids"]) else "decode"
        schedule.append(
            {
                "id": "hot",
                "before": pos,
                "scheduled": size,
                "phase": phase,
                "generated": int(pos + size >= len(req["prompt_ids"])),
            }
        )
        pos += size
    # Known hot expert groups independent of scheduler, no learned router weights used.
    routes = {
        "hot": {
            str(t): {
                str(l): [(l + t % 4 + i) % 384 for i in range(6)] for l in range(40)
            }
            for t in range(pos)
        }
    }

    def digest(value):
        return hashlib.sha256(
            json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    cases = []
    for tp in (4, 8):
        for policy in ("reference", "ced_bounded"):
            for name, placement, rows in (
                ("host_cold", "host", 0),
                ("host_lru", "host", 64),
                ("device", "device", 0),
            ):
                cache = EngramCache(rows)
                by_phase = {p: Counter() for p in ("prefill", "decode")}
                for member in schedule:
                    w = step_work(
                        [member],
                        tp,
                        requests={"hot": req},
                        routes=routes,
                        cache=cache,
                        placement=placement,
                        prefill_policy=policy,
                    )
                    p = w["phase"]
                    b = w["bytes_by_op"]
                    by_phase[member["phase"]].update(
                        {
                            "tokens": member["scheduled"],
                            "encoder_layer_tokens": p["encoder_layer_tokens"],
                            "decoder_layer_tokens": p["decoder_layer_tokens"],
                            "boundary_rows": p["decoder_boundary_kv_rows"],
                            "flops": sum(w["flops_by_op"].values()),
                            "host_bytes": b["engram_host"],
                            "device_row_read_bytes": b["engram_device"],
                            "cache_fill_bytes": b["engram_cache_fill"],
                            "routed_assignments": w["routing"]["expert_assignments"],
                            "routed_weight_bytes": b["routed_expert_weights"],
                            "compressed_kv_writes": w["csa2"]["owner_rows_written"],
                        }
                    )
                cases.append(
                    {
                        "tp": tp,
                        "prefill_policy": policy,
                        "engram": name,
                        "cache_rows_per_rank": rows,
                        **by_phase,
                    }
                )
    return {
        "model": MODEL,
        "revision": REVISION,
        "hardware_run_performed": False,
        "provenance": "CPU logical-work scenario; synthetic periodic expert IDs and checkpoint Engram row hashes",
        "request": req,
        "schedule": schedule,
        "workload_sha256": digest(req),
        "schedule_sha256": digest(schedule),
        "routes_sha256": digest(routes),
        "route_rule": "(layer + absolute_position % 4 + i) % 384, i=0..5",
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report(), indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
