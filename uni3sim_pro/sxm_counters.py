"""Optional Nsight Compute corroboration for isolated SM kernels, outside the timing run."""

import argparse
import csv
from decimal import Decimal, InvalidOperation
import io
import os
import shutil
import subprocess
import sys

from scripts.measure_collectives import save_new
from .sxm_model import machine_key
from .sxm_sku import CATALOG

METERS = (
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "lts__t_sectors_lookup_hit.sum",
    "lts__t_sectors_lookup_miss.sum",
)
SELECTION = {
    "cache_copy": ("cache_copy", 256 * 1024, 1, 0),
    "stream_copy": ("stream_copy", 256 * 1024**2, 1, 0),
    "decode": ("decode", 512, 2, 0),
    "prefill": ("prefill", 512, 1, 0),
    "o": ("o", 16, 1, 0),
}


def parse_metrics(output):
    lines = output.splitlines()
    start = next((i for i, l in enumerate(lines) if "Metric Name" in l and "Metric Value" in l), None)
    if start is None:
        raise ValueError("no Nsight details CSV metric header")
    values = {}
    for row in csv.DictReader(io.StringIO("\n".join(lines[start:]))):
        name = row.get("Metric Name")
        if name not in METERS:
            continue
        key = row["ID"]
        unit = "byte" if name in METERS[:2] else "sector"
        if not key or row["Metric Unit"].lower() != unit:
            raise ValueError("unexpected counter unit or kernel ID")
        try:
            value = Decimal(row["Metric Value"].replace(",", ""))
        except (InvalidOperation, AttributeError) as exc:
            raise ValueError("unavailable hardware counter") from exc
        if not value.is_finite() or value < 0 or value != int(value):
            raise ValueError("invalid event count")
        group = values.setdefault(key, {})
        if name in group:
            raise ValueError("duplicate kernel metric")
        group[name] = int(value)
    if not values or any(set(r) != set(METERS) for r in values.values()):
        raise ValueError("incomplete kernel counters")
    read, write, hits, misses = (sum(r[k] for r in values.values()) for k in METERS)
    return dict(
        kernels=len(values),
        dram_read_bytes=read,
        dram_write_bytes=write,
        l2_hit_sectors=hits,
        l2_miss_sectors=misses,
        l2_sector_hit_fraction=hits / (hits + misses) if hits + misses else None,
    )


def probe_command(ncu, python, target, rank, op, dest):
    return [
        ncu,
        "--csv",
        "--page",
        "details",
        "--print-details",
        "all",
        "--print-units",
        "base",
        "--clock-control",
        "none",
        "--cache-control",
        "none",
        "--replay-mode",
        "kernel",
        "--nvtx",
        "--nvtx-include",
        "uni3_measured/",
        "--metrics",
        ",".join(METERS),
        "--log-file",
        str(dest),
        python,
        "-m",
        "uni3sim_pro.sxm_counters",
        "--target",
        target,
        "--rank",
        str(rank),
        "--op",
        op,
    ]


def collect(profile, out):
    from .tp2_cli import inventory

    if profile["source_kind"] != "cuda":
        raise ValueError("counters require a measured SXM operator profile")
    ncu = shutil.which("ncu")
    if not ncu:
        raise ValueError("Nsight Compute CLI ncu is missing on this node")
    machine = inventory(profile["target"])
    if machine_key(machine) != profile["machine"]:
        raise ValueError("counter job must use the same node, GPUs and environment")
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for rank, device in enumerate(machine["devices"]):
        for op, case in SELECTION.items():
            path = out / f"rank-{rank}-{op}.csv"
            cmd = probe_command(ncu, sys.executable, profile["target"], rank, op, path)
            subprocess.run(cmd, check=True, env=dict(os.environ, LC_ALL="C"))
            rows.append(
                dict(
                    rank=rank,
                    uuid=device["uuid"],
                    case=list(case),
                    csv=path.name,
                    **parse_metrics(path.read_text()),
                )
            )
    save_new(
        out / "counters.json",
        dict(
            schema=1,
            source_kind="ncu",
            target=profile["target"],
            machine=profile["machine"],
            profile_train_id=profile["train_id"],
            ncu_version=subprocess.check_output([ncu, "--version"], text=True).strip(),
            scope="isolated GPU kernels",
            rows=rows,
        ),
    )


def attach(report, profile, counters):
    if (
        profile["source_kind"] != "cuda"
        or counters["source_kind"] != "ncu"
        or counters["target"] != report["target"]
        or counters["machine"] != profile["machine"]
        or counters["profile_train_id"] != profile["train_id"]
    ):
        raise ValueError("counters and current training node or profile differ")
    expected = {(r, tuple(c)) for r in range(2) for c in SELECTION.values()}
    observed = set()
    for row in counters["rows"]:
        key = (row["rank"], tuple(row["case"]))
        if (
            key not in expected
            or key in observed
            or row["uuid"] != profile["machine"]["devices"][key[0]]["uuid"]
        ):
            raise ValueError("counter identity, ownership or case mismatch")
        observed.add(key)
    if observed != expected:
        raise ValueError("incomplete counter grid")
    report["storage"].update(physical_counters="ncu_isolated_kernels", counter_evidence=counters)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", choices=CATALOG, required=True)
    p.add_argument("--rank", type=int, choices=(0, 1), required=True)
    p.add_argument("--op", choices=SELECTION, required=True)
    a = p.parse_args()
    import torch
    from vllm.attention.utils.fa_utils import get_flash_attn_version
    from .sxm_probe import build_work
    from .tp2_cli import inventory

    torch.cuda.set_device(a.rank)
    inventory(a.target)
    work = build_work(torch, None, SELECTION[a.op], a.rank, get_flash_attn_version())
    (call,) = work.calls
    for _ in range(5):
        call()
    torch.cuda.synchronize()
    with torch.cuda.nvtx.range("uni3_measured"):
        call()
        torch.cuda.synchronize()
    work.check()


if __name__ == "__main__":
    main()
