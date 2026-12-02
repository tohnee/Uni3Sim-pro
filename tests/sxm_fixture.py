"""Deterministic positive samples for exercising artifact joins and fitting on CPU."""

from copy import deepcopy
from tests.tp2_fixture import journals
from uni3sim_pro.calibration import REVISION
from uni3sim_pro.sxm_model import CONTRACT, cases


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
    for op, x, b, q in cases(split):
        times = []
        for i in range(2):
            n = round(
                (800 + (sum(map(ord, op)) % 1200) + x * b / 40 + q * 3)
                * (1 + i / 20)
                * (1 if target.startswith("h20-") else 0.8)
            )
            times.append(
                dict(rank=i, uuid=devices[i]["uuid"], gpu_ns=[n, n + 2, n + 4], host_submit_ns=[80, 85, 90])
            )
        rows.append(dict(case=[op, x, b, q], ranks=times))
    return dict(
        schema=1,
        contract=CONTRACT,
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
