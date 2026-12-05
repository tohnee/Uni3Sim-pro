"""Replay identical synthetic token IDs, arrivals and fixed membership on two adapters."""

import argparse
import gzip
import json
import tempfile
from pathlib import Path

from uni3sim_pro import ds41_cli, qwen4_cli


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def boundary(trace):
    r = trace["requests"][0]
    r["prompt_ids"] = [61 + (n % 71) for n in range(2051)]
    steps = []
    start = 0
    for count in (511, 512, 512, 512):
        steps.append({"members": [{"id": "long", "before": start, "scheduled": count}]})
        start += count
    for step in trace["steps"][1:]:
        for m in step["members"]:
            if m["id"] == "long":
                if m["before"] == 4:
                    m.update(before=start, scheduled=2051 - start)
                else:
                    m["before"] += 2051 - 9
        steps.append(step)
    trace["steps"] = steps


def compare(out, world, messages, *, fixture="smoke", host_gbytes_s=None):
    if fixture not in {"boundary", "smoke"}:
        raise ValueError("unknown synthetic fixture")
    summary = {
        "world_size": world,
        "source": "synthetic",
        "hardware_run_performed": False,
        "timing_source": "uncalibrated_resource_timeline",
        "metric_view": "inferencex",
        "models": {},
    }
    for name, cli in (("ds41", ds41_cli), ("qwen4", qwen4_cli)):
        trace = cli.smoke_input()
        if fixture == "boundary":
            boundary(trace)
        rates = cli.RATES.copy()
        if host_gbytes_s is not None:
            rates["host_gbytes_s"] = host_gbytes_s
        write(out / (name + "-trace.json"), trace)
        r = cli.simulate(
            trace,
            world,
            resource_timeline=True,
            message_model=messages,
            budget=512 if fixture == "boundary" else 16,
            rates=rates,
        )
        for k in ("workload_sha256", "schedule_sha256"):
            if summary.setdefault(k, r[k]) != r[k]:
                raise ValueError("identical workload and schedule required")
        with (
            (out / (name + ".json.gz")).open("wb") as f,
            gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as gz,
        ):
            gz.write(json.dumps(r, separators=(",", ":"), allow_nan=False).encode())
        row = {
            k: r[k]
            for k in ("model", "revision", "assumptions", "first_shape_difference")
        }
        for mode in ("fixed", "free"):
            branch = r[mode]
            metrics = branch["scores"]["inferencex"]
            row[mode] = {
                k: metrics[k]
                for k in (
                    "duration_ns",
                    "output_tokens",
                    "p90_ttft_ns",
                    "p90_tpot_ns",
                    "output_tok_s",
                )
            }
            row[mode].update(
                batches=len(branch["steps"]),
                resource_summary=branch["resource_summary"],
            )
        summary["models"][name] = row
    write(out / "summary.json", summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--world-size", choices=[4, 8], type=int, default=8)
    p.add_argument("--message-model", type=Path)
    p.add_argument("--host-gbytes-s", type=float)
    p.add_argument("--fixture", choices=["smoke", "boundary"], default="smoke")
    a = p.parse_args()
    if a.out.exists() or a.out.is_symlink():
        p.error("choose a new output directory")
    messages = json.loads(a.message_model.read_text()) if a.message_model else None
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out.parent) as tmp:
        out = Path(tmp) / "results"
        out.mkdir()
        compare(
            out,
            a.world_size,
            messages,
            fixture=a.fixture,
            host_gbytes_s=a.host_gbytes_s,
        )
        out.rename(a.out)
    print(a.out / "summary.json")


if __name__ == "__main__":
    main()
