"""Deterministic positive samples for exercising artifact joins and fitting on CPU."""

from copy import deepcopy
from tests.tp2_fixture import journals
from uni3sim_pro.calibration import REVISION
from uni3sim_pro.sxm_model import CONTRACT, MIXED_GRID, cases


def measurement(target, split):
    _, sched, workers = journals("off", "train", target)
    p = sched[0]["profile"]
    devices = [w[0]["device"] for w in workers]
    machine = {
        k: deepcopy(p[k])
        for k in ("target", "architecture", "torch", "cuda", "nccl", "driver", "topology", "nccl_env")
    }
    machine.update(devices=devices, host_boot_id="fixture-clock", peer_access=[True, True])
    rows = []
    for case in cases(split):
        op, x, b, q = case
        if op == "mixed_layout":
            # A deterministic artificial price that changes with attended KV length.
            x, b, q = sum(a * k for a,k in zip(x,b,strict=True)), 1, sum(x)
        times = []
        for i in range(2):
            n = round(
                (800 + (sum(map(ord, "mixed" if op == "mixed_layout" else op)) % 1200) + x * b / 40 + q * 3)
                * (1 + i / 20)
                * (1 if target.startswith("h20-") else 0.8)
            )
            times.append(
                dict(rank=i, uuid=devices[i]["uuid"], gpu_ns=[n, n + 2, n + 4], host_submit_ns=[80, 85, 90])
            )
        rows.append(dict(case=list(case), ranks=times))
    return dict(
        schema=1,
        contract=CONTRACT,
        mixed_layout_grid=MIXED_GRID,
        model_revision=REVISION,
        target=target,
        source_kind="synthetic_fixture",
        run_id=split + "-" + target,
        split=split,
        machine=machine,
        runtime={"vllm": "0.11.0", "attention": "fixture"},
        repeats=3,
        rows=rows,
    )
