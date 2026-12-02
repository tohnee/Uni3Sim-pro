"""Rebuild the interconnect figure from the released measurements (Matplotlib optional)."""

import argparse
import gzip
import json
from pathlib import Path


def series(root):
    with gzip.open(root / "sweep-shortlist/candidates.jsonl.gz", "rt") as stream:
        errors = sorted(
            100 * (r["proxy"]["tpot_ns"] / r["packet"]["tpot_ns"] - 1)
            for r in map(json.loads, stream)
            if r["packet"] and r["proxy"]
        )
    steps = json.loads((root / "attribution.json").read_text())["steps"]
    contributions = {}
    for step in steps[:2]:
        for key, row in step["shapes"].items():
            contributions.setdefault(key.partition("/")[0], []).append(row["contribution_ns"] / 1000)
    return errors, contributions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--evidence", type=Path, default=Path(__file__).resolve().parents[1] / "evidence/interconnect"
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    errors, contrib = series(args.evidence)
    plt.rcParams.update(
        {"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 13}
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    left.plot(errors, np.arange(1, len(errors) + 1) / len(errors), color="#176579", linewidth=2)
    left.axvline(0, color="#79848d", lw=1, ls="--")
    left.set(
        xlabel="Signed TPOT difference vs packet simulation (%)",
        ylabel="Fraction of paired candidates",
        title=f"Design sweep · {len(errors):,} paired candidates",
        ylim=(0, 1.03),
    )
    left.grid(axis="y", alpha=0.2)
    x = np.arange(2)
    for offset, (op, label, color) in zip(
        (-0.18, 0.18),
        [("all_reduce", "AllReduce", "#176579"), ("all_gather", "AllGather", "#ba713b")],
        strict=True,
    ):
        bars = right.bar(x + offset, contrib[op], 0.35, color=color, label=label)
        right.bar_label(bars, fmt="%+.3f", padding=3, fontsize=9)
    right.axhline(0, color="#79848d", lw=1)
    right.set(
        xticks=x,
        xticklabels=["Prefill step", "Decode step"],
        ylabel="Surrogate minus packet (µs / step)",
        title="Qwen3-4B TP2 · signed contributions",
        ylim=(-4.9, 3.0),
    )
    right.legend(loc="lower left", ncols=2, frameon=False, fontsize=9)
    fig.savefig(args.out, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
