"""Two independent CUDA clock origins and the three Qwen graph shapes, all timings invented for tests."""

from copy import deepcopy

from tests.test_calibration import sample


def journals(arm="on", tag="eval", target="h200"):
    run = tag + "-" + arm
    profile = sample()["profile"]
    profile.update(
        tensor_parallel=2,
        custom_all_reduce=arm,
        target=target,
        nccl=[2, 27, 3],
        topology="fixture node with two ranks",
        nccl_env={"NCCL_ALGO": "Ring"},
    )
    devices = [
        dict(
            rank=r,
            name="fixture " + target.upper(),
            uuid=f"fixture-{target}-{r}",
            memory_bytes=1024**3,
            device=r,
        )
        for r in range(2)
    ]
    head = dict(kind="meta", run_id=run, clock_id="fixture-clock", source_kind="synthetic_fixture")
    if target in ("h20-sxm-141gb","h100-sxm-80gb"):
        h20=target=="h20-sxm-141gb"
        profile["prefix_caching"]=False
        profile["architecture"]=[]
        for d in devices:
            d.update(name="fixture NVIDIA H20-3e" if h20 else "fixture NVIDIA H100 80GB HBM3",memory_bytes=(140 if h20 else 79)*2**30)
            profile["architecture"].append(dict(rank=d["rank"],compute_capability=[9,0],pci_device_id="0x232c10de" if h20 else "0x233010de",pci_bus_id=f"fixture-bus-{d['rank']}"))
    tail = dict(kind="sealed", run_id=run, clock_id="fixture-clock")
    sched = [dict(head, profile=profile)]
    alloc = dict(
        num_blocks=64,
        reserved_bytes=75497472,
        groups=[
            dict(
                layers=36,
                kv_heads=4,
                head_dim=128,
                dtype="bfloat16",
                block_tokens=16,
                layer_page_bytes=32768,
            )
        ],
    )
    ranks = [
        [
            dict(
                head,
                device=d,
                attention=["FLASH_ATTN"],
                allocator=deepcopy(alloc),
                effective_nccl_env=profile["nccl_env"],
            )
        ]
        for d in devices
    ]
    base = 9000000000
    keys = [f"cmpl-{run}-{x}-0" for x in ("a", "b")]
    rows = [
        dict(
            id=k,
            prompt_ids=[10 + i, 20, 30, 40],
            prompt_tokens=4,
            output_tokens=4,
            issue_ns=base + i * 40000,
            scheduled_ns=base,
            chunks=[],
        )
        for i, k in enumerate(keys)
    ]
    t = base + 90000
    for step in range(4):
        inp = 40960 if step == 0 else 10240
        rank_steps = []
        for r in range(2):
            gpu0 = (r + 1) * 3000000000 + (t - base)
            ops = []
            cursor = 70000
            for j in range(74):
                ag = j == 73
                custom = not ag and arm == "on" and j != 72
                size = 303872 if ag else inp
                core = (18000 if ag else 3000 if custom else 4300) + 100 * r + (100 if tag == "eval" else 0)
                core0 = cursor + 500
                end = core0 + core + (2000 if ag else 200)
                ops.append(
                    dict(
                        kind="all_gather" if ag else "all_reduce",
                        dtype="bfloat16",
                        input_shape=[2, 75968] if ag else [8 if step == 0 else 2, 2560],
                        input_contiguous=True,
                        dim=1 if ag else None,
                        output_shape=[2, 151936] if ag else [8 if step == 0 else 2, 2560],
                        input_bytes=size,
                        output_bytes=size * (2 if ag else 1),
                        path="torch_nccl" if ag else "custom" if custom else "pynccl",
                        begin_ns=cursor,
                        end_ns=end,
                        core_begin_ns=core0,
                        core_end_ns=core0 + core,
                    )
                )
                cursor = end + 600
            span = cursor + 60000
            rank_steps.append(span)
            ranks[r].append(
                dict(
                    kind="step",
                    id=step,
                    batch=[(k, 4 + step - 1 if step else 0, 1 if step else 4) for k in keys],
                    runner_start_ns=t + 1000 + r * 700,
                    runner_end_ns=t + 10000 + span + r * 700,
                    gpu_start_ns=gpu0,
                    gpu_end_ns=gpu0 + span,
                    gpu_ns=span,
                    ops=ops,
                )
            )
        release = t + max(rank_steps) + 30000
        members = []
        for i, k in enumerate(keys):
            ids = [1000 + i * 4 + step]
            rows[i]["chunks"].append([release + 10000 + i * 300, ids])
            members.append(
                dict(id=k, before=4 + step - 1 if step else 0, scheduled=1 if step else 4, ids=ids)
            )
        sched.append(dict(kind="step", id=step, start_ns=t, release_ns=release, members=members))
        t = release + 12000
    for row in rows:
        row.update(
            first_choice_ns=row["chunks"][0][0],
            last_choice_ns=row["chunks"][-1][0],
            complete_ns=row["chunks"][-1][0] + 7000,
        )
    window = dict(window_start_ns=base, window_end_ns=t + 10000, requests=rows)
    for journal in [sched, *ranks]:
        journal.append(deepcopy(tail))
    return window, sched, ranks


def fixture_micro(raw):
    from scripts.measure_collectives import plan
    from uni3sim_pro.tp2_cli import GRAPH

    micro = plan(GRAPH)
    p = raw["profile"]
    micro.update(
        hardware_run_performed=False,
        source_kind="synthetic_fixture",
        hardware=p["devices"],
        versions=dict(torch=p["torch"], cuda=p["cuda"], nccl=p["nccl"]),
        topology=p["topology"],
        nccl_env=p["nccl_env"],
        repeats=3,
    )
    for s in micro["shapes"]:
        s["samples_by_rank_ns"] = [[1000, 1100, 1200], [1500, 1550, 1600]]
        s["samples_rank_max_ns"] = [1500, 1550, 1600]
    return micro


def write_rank(path, rows):
    import json

    with path.open("x") as fp:
        for row in rows:
            fp.write(json.dumps(row, separators=(",", ":")) + "\n")


def write_fixture(out, target):
    from multiprocessing import get_context

    from scripts.measure_collectives import save_new
    from uni3sim_pro.tp2_cli import merge_directory

    ctx = get_context("spawn")
    for arm in ("on", "off"):
        for role in ("train", "eval", "control"):
            run = out / (arm + "-" + role)
            run.mkdir()
            window, scheduler, workers = journals(arm, role, target)
            meta = scheduler[0]
            save_new(
                run / "run.json",
                dict(run_id=meta["run_id"], clock_id=meta["clock_id"], kind=meta["source_kind"],
                     state="complete", device_identity=target, recipe={"target":target,"custom_all_reduce":arm}),
            )
            save_new(run / "workload.json", dict(schema=1, requests=[
                dict(id=r["id"][len("cmpl-"+meta["run_id"]+"-"):-2],prompt_ids=r["prompt_ids"],
                     output_tokens=r["output_tokens"],at_ns=r["scheduled_ns"]-window["window_start_ns"])
                for r in window["requests"]]))
            save_new(run / "client.json", window)
            if role == "control":
                continue
            write_rank(run / "scheduler.jsonl", scheduler)
            children = [
                ctx.Process(target=write_rank, args=(run / f"rank-{r}.jsonl", records))
                for r, records in enumerate(workers)
            ]
            for child in children:
                child.start()
            for child in children:
                child.join()
                if child.exitcode:
                    raise RuntimeError("synthetic rank process failed")
            raw = merge_directory(run)
            save_new(run / "capture.json", raw)
            if arm == "on" and role == "train":
                save_new(out / "micro.json", fixture_micro(raw))
