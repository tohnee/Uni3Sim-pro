"""Two-rank cluster recipe, journal assembly and paired serving experiment."""

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from time import monotonic, sleep

from scripts.measure_collectives import nccl_settings, plan, save_new, supplemental_plan

from .calibration import METRICS, ROOT
from .calibration_cli import (
    add_options,
    boot_clock,
    launch_config,
    managed,
    observer_overhead,
)
from .tp2_analysis import compare_pair
from .tp2_merge import merge
from .sxm_sku import CATALOG, TP_TARGETS, matches_family, verify_board

GRAPH = ROOT / "evidence/interconnect/qwen-packet"


def read(path):
    return json.loads(Path(path).read_text())


def tp2_launch(args, observed=True):
    if args.kv == "resident" and args.require_copy:
        raise ValueError("required offload copies need --kv cpu-offload")
    cfg = launch_config(args, observed=False)
    argv = cfg["server_argv"]
    argv[argv.index("--tensor-parallel-size") + 1] = "2"
    argv[argv.index("--distributed-executor-backend") + 1] = "mp"
    argv.append("--no-async-scheduling")
    if observed:
        argv.extend(
            [
                "--worker-cls",
                "uni3sim_pro.tp2_vllm.TP2Worker",
                "--scheduler-cls",
                "uni3sim_pro.tp2_vllm.TP2Scheduler",
            ]
        )
    if args.arm == "off":
        argv.append("--disable-custom-all-reduce")
    cfg["environment"].update(VLLM_WORKER_MULTIPROC_METHOD="spawn", NCCL_ALGO="Ring")
    return cfg


def physical_pci(uuids, listing, *, world_size=2):
    def normalized(uuid):
        return uuid.lower().removeprefix("gpu-")

    inventory = {}
    for line in listing.splitlines():
        uuid, bus = (s.strip() for s in line.split(","))
        inventory[normalized(uuid)] = bus
    buses = [inventory.get(normalized(uuid)) for uuid in uuids]
    if len(buses) != world_size or None in buses or len(set(buses)) != world_size:
        raise ValueError(f"require {world_size} distinct physical NVIDIA PCI devices, check UUIDs and MIG allocation")
    return buses


def inventory(target):
    import importlib.metadata as metadata

    import torch

    if platform.system() != "Linux" or not torch.cuda.is_available() or torch.cuda.device_count() != 2:
        raise ValueError("reserve two visible NVIDIA GPUs on a single Linux node")
    if not torch.distributed.is_nccl_available() or metadata.version("vllm") != "0.11.0":
        raise ValueError("requires pinned vLLM 0.11.0 and NCCL")
    devices = []
    architectures = []
    for rank in range(2):
        p = torch.cuda.get_device_properties(rank)
        if not matches_family(p.name, target):
            raise ValueError(f"requested {target!r}, found {p.name!r} at visible rank {rank}")
        devices.append(
            dict(rank=rank, device=rank, uuid=str(p.uuid), name=p.name, memory_bytes=p.total_memory)
        )
        architectures.append(
            dict(
                rank=rank,
                compute_capability=[p.major, p.minor],
                sm_count=p.multi_processor_count,
                l2_bytes=getattr(p, "L2_cache_size", getattr(p, "l2_cache_size", None)),
                hbm_capacity_bytes=p.total_memory,
            )
        )
    if len({d["uuid"] for d in devices}) != 2:
        raise ValueError("two distinct visible device UUIDs required")

    def smi(*args):
        return subprocess.check_output(["nvidia-smi", *args], text=True).strip()

    buses = physical_pci(
        [d["uuid"] for d in devices], smi("--query-gpu=uuid,pci.bus_id", "--format=csv,noheader")
    )
    for a, bus in zip(architectures, buses, strict=True):
        a["pci_bus_id"] = bus
    if target in CATALOG:
        ids = dict(tuple(field.strip().lower() for field in row.split(",")) for row in
                   smi("--query-gpu=pci.bus_id,pci.device_id","--format=csv,noheader").splitlines())
        for device,arch in zip(devices,architectures,strict=True):
            arch["pci_device_id"]=ids.get(arch["pci_bus_id"].lower())
            verify_board(target,device,arch)
    return dict(
        target=target,
        devices=devices,
        architecture=architectures,
        host_boot_id=boot_clock(),
        topology=smi("topo", "-m"),
        driver=smi("--query-gpu=driver_version", "--format=csv,noheader").splitlines()[0],
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        nccl=list(torch.cuda.nccl.version()),
        peer_access=[torch.cuda.can_device_access_peer(0, 1), torch.cuda.can_device_access_peer(1, 0)],
        nccl_env=nccl_settings(os.environ),
    )


def probe_inventory(target, out, env):
    command = [sys.executable, "-m", "uni3sim_pro", "tp2", "inventory", "--target", target]
    machine = json.loads(subprocess.check_output(command, cwd=ROOT, env=env, text=True))
    save_new(out / "machine.json", machine)
    diagnostics = subprocess.check_output(["nvidia-smi", "-q"], env=env, text=True)
    (out / "nvidia-smi.txt").write_text(diagnostics)
    return machine


def merge_directory(path, deadline=0):
    state = read(path / "run.json")
    paths = [path / (name + ".jsonl") for name in ("scheduler", "rank-0", "rank-1")]
    # The executor returns rank 0 only. Wait for the other rank's flushed seal.
    end = monotonic() + deadline
    while True:

        def sealed(p):
            if not p.is_file():
                return False
            with p.open("rb") as fp:
                fp.seek(max(0, p.stat().st_size - 2048))
                tail = fp.read()
            parts = tail.splitlines()
            if not tail.endswith(b"\n") or not parts:
                return False
            try:
                return json.loads(parts[-1]).get("kind") == "sealed"
            except (ValueError, UnicodeError):
                return False

        if all(sealed(p) for p in paths):
            break
        if monotonic() >= end:
            raise ValueError("missing sealed scheduler/rank journal")
        sleep(0.05)
    journals = [[json.loads(line) for line in p.read_text().splitlines()] for p in paths]
    meta = journals[0][0]
    if (meta["run_id"], meta["clock_id"], meta["source_kind"]) != (
        state["run_id"],
        state["clock_id"],
        state["kind"],
    ):
        raise ValueError("client run and scheduler identity differ")
    return merge(read(path / "client.json"), journals[0], journals[1:])


def checked_capture(run):
    original = read(run / "capture.json")
    rebuilt = merge_directory(run)
    if original != rebuilt:
        raise ValueError(f"capture differs from the client and rank journals in {run}")
    return rebuilt


def paired_client_control(out, arm, evaluation):
    from .tp2_analysis import cohort

    observed, control = out / (arm + "-eval"), out / (arm + "-control")
    if not control.is_dir():
        return {"status": "pending_uninstrumented_control"}
    traced_state, state = [read(d/"run.json") for d in (observed, control)]
    expected = "client_control" if evaluation["kind"] == "vllm_cuda" else "synthetic_fixture"
    if (state["kind"] != expected or state["run_id"] == evaluation["run_id"]
        or state["clock_id"] != evaluation["clock_id"] or traced_state["run_id"] != evaluation["run_id"]
        or any(control.glob("rank-*.jsonl")) or (control/"scheduler.jsonl").exists()
        or any("uni3sim_pro.tp2_vllm." in arg for arg in state.get("argv", []))):
        raise ValueError("client control must be an independent uninstrumented session on the same host")
    client = dict(read(control/"client.json"), run_id=state["run_id"], profile={"tensor_parallel":2})
    if cohort(client) != cohort(evaluation):
        raise ValueError("client control scheduled cohort differs")
    def outputs(raw):
        prefix = len("cmpl-" + raw["run_id"] + "-")
        return {r["id"][prefix:-2]: [token for _, ids in r["chunks"] for token in ids] for r in raw["requests"]}
    scores = observer_overhead(evaluation, client, traced_state, state,
                               read(observed/"workload.json"), read(control/"workload.json"))
    return dict(status="paired", control_run_id=state["run_id"], same_output_ids=outputs(client)==outputs(evaluation),
                **scores)


def comparison(out, backend, destination=None):
    caps = {
        arm: {role: checked_capture(out / (arm + "-" + role)) for role in ("train", "eval")}
        for arm in ("on", "off")
    }
    micro = read(out / "micro.json")
    extra = out / "micro-service.json"
    report = compare_pair(caps, micro, backend, supplemental=read(extra) if extra.is_file() else None)
    summary = dict(
        target=report["target"],
        source_kind=report["source_kind"],
        hardware_run_performed=report["hardware_run_performed"],
        arms={},
        messages=report["reference_messages"],
        error_change_on_minus_off_pp=report["error_change_on_minus_off_pp"],
        on_minus_off=report["on_minus_off"],
        paired_requests=report["paired_requests"],
    )
    for arm, value in report["arms"].items():
        replay = value["replay"]
        summary["arms"][arm] = dict(
            eval_steps=len(replay["observed_steps"]),
            eval_calls=sum(r["calls"] for r in value["collectives"]),
            branches={
                b: {m: replay["branches"][b][m] for m in (*METRICS, "output_tok_s_per_allocated_gpu")}
                for b in ("client", "locked_profile", "free")
            },
            errors={b: replay["errors"][b] for b in ("locked_profile", "free")},
            coverage=replay["coverage"],
            dispatch_counts=value["training_repriced"]["counts"],
            eval_dispatch=value["dispatch"],
            free_minus_locked_no_idle=value["policy_delta"],
            first_shape_difference=replay["first_shape_difference"],
            missing_service_reference_shapes=value["missing_service_reference_shapes"],
            collectives=value["collectives"],
        )
    for arm in ("on", "off"):
        summary["arms"][arm]["observer_overhead"] = paired_client_control(out, arm, caps[arm]["eval"])
    dest = destination or out
    if (dest / "report.json").exists() or (dest / "summary.json").exists():
        raise ValueError("comparison already exists; select a fresh output directory")
    save_new(dest / "report.json", report)
    save_new(dest / "summary.json", summary)


def scenario(a):
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    if a.action == "smoke":
        from tests.tp2_fixture import write_fixture

        write_fixture(out, a.target)
        comparison(out, "conformance")
        return
    env = dict(os.environ, NCCL_ALGO="Ring")
    probe_inventory(a.target, out, env)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node",
            "2",
            "scripts/measure_collectives.py",
            "--run",
            str(GRAPH),
            "--out",
            str(out / "micro.json"),
            "--warmup",
            str(a.warmup),
            "--repeats",
            str(a.repeats),
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    # Counterbalance traced train/eval order and bracket the traced captures with control runs.
    for arm, role in (
        ("off", "control"),
        ("on", "train"),
        ("off", "train"),
        ("off", "eval"),
        ("on", "eval"),
        ("on", "control"),
    ):
        c = argparse.Namespace(**vars(a))
        c.arm = arm
        c.out = out / (arm + "-" + role)
        managed(c, control=role == "control")
    train_paths = [out / (arm + "-train") / "capture.json" for arm in ("on", "off")]
    if supplemental_plan(read(out / "micro.json"), [read(p) for p in train_paths])["shapes"]:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node",
                "2",
                "scripts/measure_collectives.py",
                "--run",
                str(GRAPH),
                "--out",
                str(out / "micro-service.json"),
                "--service-training",
                *map(str, train_paths),
                "--warmup",
                str(a.warmup),
                "--repeats",
                str(a.repeats),
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
    child = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    subprocess.run(
        [sys.executable, "-m", "uni3sim_pro", "tp2", "compare", "--run", str(out), "--backend", "vllm"],
        cwd=ROOT,
        env=child,
        check=True,
    )


def configure(commands):
    p = commands.add_parser("tp2", help="two-rank Qwen calibration and holdout replay")
    sub = p.add_subparsers(dest="action", required=True)
    for name in (
        "inventory",
        "plan",
        "capture",
        "control",
        "live",
        "smoke",
        "transport-smoke",
        "merge",
        "compare",
    ):
        c = sub.add_parser(name)
        if name not in ("merge", "compare"):
            c.add_argument("--target", choices=TP_TARGETS, required=True)
        if name in ("plan", "capture", "control", "live", "transport-smoke"):
            add_options(c)
            c.set_defaults(workload=ROOT / "config/qwen-tp2-plan.json")
        if name in ("capture", "control"):
            c.add_argument("--arm", choices=("on", "off"), required=True)
        if name in ("capture", "control", "live", "smoke", "transport-smoke", "merge"):
            c.add_argument("--out", type=Path, required=True)
        if name == "live":
            c.add_argument("--warmup", type=int, default=20)
            c.add_argument("--repeats", type=int, default=100)
        if name in ("merge", "compare"):
            c.add_argument("--run", type=Path, required=True)
        if name == "compare":
            c.add_argument("--backend", choices=("conformance", "vllm"), required=True)
            c.add_argument("--out", type=Path)


def execute(a):
    if a.action == "plan":
        launch = {}
        for a.arm in ("off", "on"):
            launch[a.arm] = tp2_launch(a)
        print(
            json.dumps(
                dict(
                    target=a.target,
                    hardware_run_performed=False,
                    messages=plan(GRAPH)["shapes"],
                    launch=launch,
                    control=tp2_launch(a, False),
                ),
                indent=2,
            )
        )
    elif a.action == "inventory":
        print(json.dumps(inventory(a.target)))
    elif a.action in ("capture", "control"):
        managed(a, control=a.action == "control")
    elif a.action == "transport-smoke":
        a.arm = "off"
        managed(a, fixture=True)
    elif a.action in ("live", "smoke"):
        scenario(a)
    elif a.action == "merge":
        save_new(a.out, merge_directory(a.run))
    elif a.action == "compare":
        comparison(a.run, a.backend, a.out)
