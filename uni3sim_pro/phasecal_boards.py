"""Collate independent host-Engram TP8 diagnoses using the same scheduled workload."""

import argparse
import json
from pathlib import Path

from scripts.measure_collectives import save_new

METRICS = ("p90_ttft_ns", "p90_tpot_ns", "output_tok_s")


def compare_platforms(h20, h100):
    results = {}
    for sku, board in (("h20-sxm-141gb", h20), ("h100-sxm-80gb", h100)):
        if (
            board["target"] != sku
            or board["engram_placement"] != "host"
            or board["world_size"] != 8
            or board["experiment"] != h20["experiment"]
            or board["planned_arrival_sha256"] != h20["planned_arrival_sha256"]
            or board["hardware_run_performed"] != h20["hardware_run_performed"]
        ):
            raise ValueError(
                "expected matched TP8 host Engram sessions and identical planned arrival cohort"
            )
        modes = {}
        for mode in ("fixed", "free", "observed", "control"):
            off = board["arms"]["off"]["scores"][mode]
            on = board["arms"]["on"]["scores"][mode]
            modes[mode] = {
                m: {
                    "off": off[m],
                    "on": on[m],
                    "percent_change": 100 * (on[m] - off[m]) / off[m]
                    if off[m] and on[m] is not None
                    else None,
                }
                for m in METRICS
            }
        results[sku] = modes
    return {
        "schema": 1,
        "world_size": 8,
        "experiment": h20["experiment"],
        "engram_placement": "host",
        "planned_arrival_sha256": h20["planned_arrival_sha256"],
        "hardware_run_performed": h20["hardware_run_performed"],
        "boards": results,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for label in ("h20", "h100", "out"):
        p.add_argument("--" + label, required=True, type=Path)
    a = p.parse_args()
    save_new(
        a.out,
        compare_platforms(
            json.loads(a.h20.read_text()), json.loads(a.h100.read_text())
        ),
    )


if __name__ == "__main__":
    main()
